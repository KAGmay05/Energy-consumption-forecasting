"""LSTM codificador-decodificador para el consumo horario a 14 días (docs/modelado/lstm.md).

Responde al mismo planteamiento que LightGBM (docs/modelado/decisiones.md, secciones 1 a 3): origen
diario a las 00:00 hora local, 337 pasos (14 días), los mismos pliegues y la misma matriz de salida,
alineada con el ForecastGrid. Da un pronóstico puntual, la media, no cuantiles.

Planteamiento
- Codificador: una LSTM lee las 168 horas (7 días) que terminan en el origen t0, con el consumo, el CL,
  el calendario y la temperatura de cada hora. Su estado final resume la semana.
- Decodificador: otra LSTM parte de ese estado y recorre las 337 horas del horizonte con lo que se
  conoce de cada una: calendario, temperatura de ERA5 (pronóstico perfecto, G9) y el consumo de la misma
  hora en los 7 días anteriores a t0. No recibe sus propios pronósticos, así que un error en una
  hora no se arrastra a las siguientes, y los 14 días salen de una sola pasada.
- Salida: la red aprende la corrección sobre la media de 7 días, que es el umbral de decisiones.md. La
  última capa empieza en cero: antes de entrenar, el pronóstico es exactamente la media de 7 días.
- Objetivo: demand_kwh dividido por la escala, la media del hogar en los 28 días anteriores al origen,
  como LightGBM. El pronóstico se multiplica de vuelta.
- Del hogar: un vector aprendido (embedding), el logaritmo de su escala y su respuesta al calor y al
  frío en el periodo de ajuste (src/features/climate_response.py). La marca de casa vacía nunca entra.
- Pérdida L2, para predecir la media y no la mediana, con cada ventana ponderada por su escala
  relativa a la del hogar (decisiones.md, pregunta 3).

Entrenamiento
- Una ventana por hogar y origen del periodo de ajuste cuyo horizonte cae entero dentro de él. Ninguna
  hora del año evaluado se ve al entrenar.
- El número de épocas se elige con parada temprana sobre los orígenes de los últimos 42 días, los mismos
  que usa LightGBM (split_origins), y después se reentrena desde cero con todo el periodo.
- Al final de cada época se guarda el estado en data/results/lstm_<pliegue>/. Si la ejecución se corta,
  el mismo comando sigue por la última época guardada y da el mismo resultado que sin el corte.

Ejecutar como módulo (desde la raíz del proyecto; conviene una GPU):

    python -m src.models.lstm_model --dry-run     # comprueba los datos y las ventanas, sin entrenar
    python -m src.models.lstm_model               # entrena y evalúa en validación
    python -m src.models.lstm_model --fold test --confirmo-test    # test: una sola vez

Guarda en data/results/ las tablas lstm_<pliegue>_*.parquet, el modelo en lstm_<pliegue>.pt y la matriz de
pronósticos en kWh en lstm_<pliegue>_pronostico.npz (se lee con load_forecast de lightgbm_model.py).
"""
import argparse
import dataclasses
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.evaluation.panel import load_panel
from src.evaluation.runner import RESULTS_DIR, evaluate_forecast, prepare, save_tables
from src.evaluation.splits import FOLDS, HISTORY_DAYS, MAX_STEPS, forecast_grid
from src.features.calendar import hour_calendar
from src.features.climate_response import SENSITIVITY_FEATURES, climate_sensitivity
from src.features.weather import load_weather_features
from src.models.lightgbm_model import fit_period_fold, save_forecast, split_origins, subgrid

DAY_HOURS = 24
WEEK_HOURS = 24 * 7  # historia que lee el codificador
SCALE_HOURS = 24 * HISTORY_DAYS
SCALE_FLOOR = 0.02  # kWh por hora: escala mínima, para no dividir por casi cero en una casa vacía
TEMP_CENTER, TEMP_SPREAD = 18.0, 6.0  # °C: dejan la temperatura de Sídney cerca de media 0 y desviación 1

HOUR_FEATURES = ["hora_local_sen", "hora_local_cos", "hora_estandar_sen", "hora_estandar_cos",
                 *(f"dia_semana_{d}" for d in range(7)), "festivo", "navidad",
                 "temp", "temp_media_dia", "temp_max_dia", "grados_frio", "grados_calor"]
ENCODER_FEATURES = [*HOUR_FEATURES, "consumo", "cl"]
DECODER_FEATURES = [*HOUR_FEATURES, "paso", "dif_temp", "media_7_dias", "lag_semana", "lag_dia_1", "cl_media_7_dias"]
STATIC_FEATURES = ["log_escala", *SENSITIVITY_FEATURES]
PANEL_COLUMNS = ("demand_kwh", "cl_estimated", "cl_kwh")


@dataclass
class Config:
    """Configuración del modelo, comprobada en validación. Las variantes se comparan solo en ese pliegue."""
    hidden_size: int = 64
    customer_dim: int = 8
    dropout: float = 0.1
    learning_rate: float = 1e-3
    lr_decay: float = 0.85  # la tasa de aprendizaje se multiplica por esto en cada época
    weight_decay: float = 1e-4
    clip_norm: float = 1.0
    batch_size: int = 256
    max_epochs: int = 12
    patience: int = 4
    early_stopping_days: int = 42
    input_clip: float = 10.0  # tope de los cocientes consumo/escala de entrada; el objetivo no se recorta
    predict_batch: int = 1024
    seed: int = 0


# ── Datos ─────────────────────────────────────────────────────────────


def hour_features(timestamps, weather):
    """Calendario y clima de cada hora del panel: float32 (horas, HOUR_FEATURES).

    La hora va como seno y coseno, para que las 23:00 queden junto a las 00:00, y el día de la semana, como
    siete columnas de 0 y 1. weather es la tabla de src/features/weather.py.
    """
    calendar = hour_calendar(timestamps)
    climate = weather.reindex(timestamps.tz_convert(None))
    columns = {}
    for name in ("hora_local", "hora_estandar"):
        angle = 2 * np.pi * calendar[name].to_numpy(dtype="float64") / DAY_HOURS
        columns[f"{name}_sen"], columns[f"{name}_cos"] = np.sin(angle), np.cos(angle)
    for d in range(7):
        columns[f"dia_semana_{d}"] = calendar["dia_semana"].to_numpy() == d
    columns["festivo"], columns["navidad"] = calendar["festivo"].to_numpy(), calendar["navidad"].to_numpy()
    for name in ("temp", "temp_media_dia", "temp_max_dia"):
        columns[name] = (climate[name].to_numpy() - TEMP_CENTER) / TEMP_SPREAD
    for name in ("grados_frio", "grados_calor"):
        columns[name] = climate[name].to_numpy() / TEMP_SPREAD
    matrix = np.column_stack([columns[name] for name in HOUR_FEATURES]).astype("float32")
    if np.isnan(matrix).any():
        raise ValueError("Falta el clima de alguna hora del panel")
    return matrix


def origin_scales(demand, positions):
    """Consumo medio de las 672 horas que terminan en cada origen: (hogares, orígenes). NaN si falta alguna."""
    positions = np.asarray(positions)
    if positions.min() < SCALE_HOURS - 1:
        raise ValueError("No hay 28 días de historia antes del primer origen")
    return np.stack([demand[:, p - SCALE_HOURS + 1: p + 1].mean(axis=1) for p in positions], axis=1)


@dataclass
class Windows:
    """Una fila por ventana: hogar, posición del origen en el panel, escala (kWh por hora) y peso en la pérdida."""
    customer: np.ndarray
    origin: np.ndarray
    scale: np.ndarray
    weight: np.ndarray
    in_horizon: np.ndarray  # (ventanas, MAX_STEPS)

    def __len__(self):
        """Número de ventanas."""
        return len(self.customer)


def make_windows(panel, grid, complete_horizon):
    """Ventanas de los orígenes de grid con los 28 días de historia completos.

    Con complete_horizon (entrenamiento) también se exige el consumo de todo el horizonte.
    El peso es la escala relativa a la escala media del hogar, como en LightGBM, con media 1.
    """
    demand, positions = panel["demand_kwh"], panel.positions(grid.origins)
    scales = origin_scales(demand, positions)
    valid = np.isfinite(scales)
    if complete_horizon:
        for j, p in enumerate(positions):
            valid[:, j] &= np.isfinite(demand[:, p + 1: p + 1 + int(grid.in_horizon[j].sum())]).all(axis=1)
    scales = np.where(valid, np.maximum(scales, SCALE_FLOOR), np.nan)
    customer, origin = np.nonzero(valid)
    if len(customer) == 0:
        raise ValueError("No hay ninguna ventana completa")
    scale = scales[customer, origin]
    mean_scale = np.bincount(customer, weights=scale) / np.maximum(np.bincount(customer), 1)
    weight = scale / mean_scale[customer]
    return Windows(customer, positions[origin], scale, weight / weight.mean(), grid.in_horizon[origin])


class WindowData:
    """El panel en la memoria del dispositivo (CPU o GPU), del que se recorta cada lote de ventanas.

    Guarda una sola vez las series de los hogares y las variables por hora, y cada lote se construye con
    índices. Así no hace falta escribir una tabla con todas las ventanas, que ocuparía varios GB.
    """

    def __init__(self, panel, fold, weather, config, device):
        """Copia al dispositivo las series del panel. fold solo se usa para la respuesta al clima de cada hogar."""
        self.device, self.input_clip = device, config.input_clip
        demand = panel["demand_kwh"]
        # Las horas sin dato o con CL estimado se rellenan con 0, pero no cuentan en la pérdida
        usable = np.isfinite(demand) & ~panel["cl_estimated"]
        sensitivity = climate_sensitivity(panel, fold, weather)
        previous = weather["temp_media_168h"].reindex(panel.timestamps.tz_convert(None)).to_numpy()
        self.demand = self._tensor(np.nan_to_num(demand))
        self.cl = self._tensor(np.nan_to_num(panel["cl_kwh"]))
        self.usable = torch.as_tensor(usable, device=device)
        self.hours = self._tensor(hour_features(panel.timestamps, weather))
        self.previous_temp = self._tensor((previous - TEMP_CENTER) / TEMP_SPREAD)
        self.sensitivity = self._tensor(np.column_stack([sensitivity[name] for name in SENSITIVITY_FEATURES]))
        self.past = torch.arange(-WEEK_HOURS + 1, 1, device=device)
        self.steps = torch.arange(1, MAX_STEPS + 1, device=device)

    def _tensor(self, values):
        """Pasa un array a un tensor float32 en el dispositivo."""
        return torch.as_tensor(np.asarray(values, dtype="float32"), device=self.device)

    def inputs(self, windows, rows):
        """Entradas del modelo para algunas ventanas, como dict con los argumentos de LSTMForecaster.forward.

        No lee ningún consumo posterior al origen: del futuro solo toma el calendario y la temperatura.
        """
        customer = torch.as_tensor(windows.customer[rows], device=self.device)
        origin = torch.as_tensor(windows.origin[rows], device=self.device)
        scale = self._tensor(windows.scale[rows])

        past = origin[:, None] + self.past
        demand = self.demand[customer[:, None], past] / scale[:, None]
        cl = self.cl[customer[:, None], past] / scale[:, None]
        clipped = demand.clamp(max=self.input_clip)
        encoder = torch.cat([self.hours[past], clipped[..., None], cl.clamp(max=self.input_clip)[..., None]], dim=-1)

        # El último origen de test tiene 336 horas y su paso 337 cae fuera del panel: se repite la última
        # hora. Ese paso no está en el horizonte y no se usa.
        future = (origin[:, None] + self.steps).clamp(max=self.hours.shape[0] - 1)
        hours = self.hours[future]
        # Posición, dentro del último día y de la última semana, de la misma hora que el paso h
        same_hour, same_week = (self.steps - 1) % DAY_HOURS, (self.steps - 1) % WEEK_HOURS
        # La media de 7 días va sin recortar, porque es la base del pronóstico; el tope es solo para las entradas
        anchor = demand.view(-1, 7, DAY_HOURS).mean(dim=1)[:, same_hour]
        daily_mean = hours[..., HOUR_FEATURES.index("temp_media_dia")]
        decoder = torch.cat([hours, torch.stack([
            (self.steps / MAX_STEPS).expand_as(anchor),
            daily_mean - self.previous_temp[origin][:, None],
            anchor.clamp(max=self.input_clip),
            clipped[:, same_week],
            clipped[:, -DAY_HOURS:][:, same_hour],
            cl.view(-1, 7, DAY_HOURS).mean(dim=1)[:, same_hour].clamp(max=self.input_clip),
        ], dim=-1)], dim=-1)
        static = torch.cat([scale.log()[:, None], self.sensitivity[customer]], dim=-1)
        return {"encoder": encoder, "decoder": decoder, "static": static, "customer": customer, "anchor": anchor}

    def targets(self, windows, rows):
        """Consumo real dividido por la escala, y el peso de cada hora (0 si no cuenta)."""
        customer = torch.as_tensor(windows.customer[rows], device=self.device)
        origin = torch.as_tensor(windows.origin[rows], device=self.device)
        future = (origin[:, None] + self.steps).clamp(max=self.demand.shape[1] - 1)
        real = self.demand[customer[:, None], future] / self._tensor(windows.scale[rows])[:, None]
        use = torch.as_tensor(windows.in_horizon[rows], device=self.device) & self.usable[customer[:, None], future]
        return real, use * self._tensor(windows.weight[rows])[:, None]


# ── Modelo ────────────────────────────────────────────────────────────


class LSTMForecaster(nn.Module):
    """Codificador-decodificador LSTM que corrige la media de 7 días.

    pronóstico = media de 7 días + corrección, las dos divididas por la escala del hogar.
    """

    def __init__(self, n_customers, config):
        """n_customers es el número de hogares: cada uno tiene su vector aprendido (embedding)."""
        super().__init__()
        self.customer = nn.Embedding(n_customers, config.customer_dim)
        fixed = config.customer_dim + len(STATIC_FEATURES)
        self.encoder = nn.LSTM(len(ENCODER_FEATURES) + fixed, config.hidden_size, batch_first=True)
        self.decoder = nn.LSTM(len(DECODER_FEATURES) + fixed, config.hidden_size, batch_first=True)
        self.dropout = nn.Dropout(config.dropout)
        self.output = nn.Linear(config.hidden_size, 1)
        # Con la última capa en cero la corrección empieza en 0: se parte de la media de 7 días
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, encoder, decoder, static, customer, anchor):
        """Consumo esperado de cada hora del horizonte, dividido por la escala: (ventanas, MAX_STEPS).

        - encoder: la semana anterior al origen, (ventanas, 168, ENCODER_FEATURES).
        - decoder: lo que se conoce de cada hora futura, (ventanas, MAX_STEPS, DECODER_FEATURES).
        - static: las variables fijas de la ventana, (ventanas, STATIC_FEATURES).
        - customer: la posición del hogar en el panel, (ventanas,).
        - anchor: la media de 7 días de la misma hora, (ventanas, MAX_STEPS).
        """
        fixed = torch.cat([self.customer(customer), static], dim=-1)[:, None, :]

        def with_household(sequence):
            """Añade los datos fijos del hogar a cada hora de la secuencia."""
            return torch.cat([sequence, fixed.expand(-1, sequence.shape[1], -1)], dim=-1)

        # Del codificador solo se usa el estado final, el resumen de la semana, con el que arranca el decodificador
        _, state = self.encoder(with_household(encoder))
        hidden, _ = self.decoder(with_household(decoder), state)
        # El decodificador no recibe sus propios pronósticos, así que un error no se arrastra a las horas siguientes
        return anchor + self.output(self.dropout(hidden)).squeeze(-1)


def weighted_l2(predicted, real, weight):
    """Error cuadrático medio ponderado. Las horas con peso 0 no cuentan.

    El error cuadrático se minimiza prediciendo la media y el absoluto, la mediana, que en un consumo
    asimétrico queda por debajo y daría más horas de batería de las reales (decisiones.md, pregunta 3).
    """
    return ((predicted - real) ** 2 * weight).sum() / weight.sum()


# ── Entrenamiento y pronóstico ────────────────────────────────────────


def default_device():
    """La GPU si hay una disponible y, si no, la CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def validation_loss(model, data, windows, config):
    """weighted_l2 de todas las ventanas juntas, sin entrenar y sin dropout.

    Suma los errores y los pesos de todos los lotes y divide al final: promediar la pérdida de cada lote
    daría el mismo peso al último, que es más pequeño.
    """
    model.eval()
    total = count = 0.0
    with torch.no_grad():
        for start in range(0, len(windows), config.predict_batch):
            rows = slice(start, start + config.predict_batch)
            real, weight = data.targets(windows, rows)
            total += float(((model(**data.inputs(windows, rows)) - real) ** 2 * weight).sum())
            count += float(weight.sum())
    return total / count


def fingerprint(config, windows, epochs):
    """Identifica un entrenamiento. Un estado guardado con otra configuración u otros datos no se reutiliza."""
    digest = hashlib.sha256(json.dumps([dataclasses.asdict(config), epochs], sort_keys=True).encode())
    for values in (windows.customer, windows.origin, windows.scale):
        digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()


def fit(data, n_customers, windows, config, epochs, validation=None, state_path=None, label=""):
    """Entrena hasta `epochs` épocas. Devuelve (modelo, historial).

    Con validation, para cuando la pérdida lleva `patience` épocas sin mejorar y devuelve el modelo de la
    mejor. Con state_path guarda el estado en cada época y, si ya existe uno de este mismo entrenamiento,
    sigue desde ahí. El azar de cada época depende solo de la semilla y de su número, así que
    un entrenamiento cortado y reanudado da lo mismo que uno seguido.
    """
    torch.manual_seed(config.seed)
    model = LSTMForecaster(n_customers, config).to(data.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    identity = fingerprint(config, windows, epochs)
    history, best = [], None
    if state_path is not None and Path(state_path).is_file():
        saved = torch.load(state_path, map_location=data.device, weights_only=True)
        if saved["identity"] == identity:
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            history, best = saved["history"], saved["best"]
            print(f"{label}: se reanuda después de la época {len(history)}", flush=True)
        else:
            print(f"{label}: {state_path} es de otra configuración u otros datos; se empieza de cero", flush=True)

    def best_epoch():
        """Número de la época con menos pérdida de validación hasta ahora."""
        return min(history, key=lambda row: row["validacion"])["epoca"]

    while len(history) < epochs and not (validation is not None and history
                                         and len(history) - best_epoch() >= config.patience):
        epoch, started = len(history) + 1, time.time()
        torch.manual_seed(config.seed * 10_000 + epoch)
        order = np.random.default_rng([config.seed, epoch]).permutation(len(windows))
        for group in optimizer.param_groups:
            group["lr"] = config.learning_rate * config.lr_decay ** (epoch - 1)
        model.train()
        losses = []
        for start in range(0, len(order), config.batch_size):
            rows = order[start:start + config.batch_size]
            loss = weighted_l2(model(**data.inputs(windows, rows)), *data.targets(windows, rows))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            # Limita el gradiente, para que un lote con picos de consumo no desajuste la red de golpe
            nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm)
            optimizer.step()
            losses.append(loss.detach())
        row = {"epoca": epoch, "entrenamiento": float(torch.stack(losses).mean())}
        if validation is not None:
            row["validacion"] = validation_loss(model, data, validation, config)
        history.append(row)
        if validation is not None and best_epoch() == epoch:
            best = {name: value.detach().clone() for name, value in model.state_dict().items()}
        if state_path is not None:
            # Se escribe aparte y se renombra: si se corta a medias, el estado anterior sigue entero
            Path(state_path).parent.mkdir(parents=True, exist_ok=True)
            partial = Path(f"{state_path}.parcial")
            torch.save({"identity": identity, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "history": history, "best": best}, partial)
            os.replace(partial, state_path)
        extra = f", validación interna {row['validacion']:.4f}" if validation is not None else ""
        print(f"{label}, época {epoch}: pérdida {row['entrenamiento']:.4f}{extra} ({time.time() - started:.0f} s)",
              flush=True)

    if validation is not None:
        model.load_state_dict(best)
    return model, history


def train(panel, fold, weather, config=None, device=None, state_dir=None):
    """Elige el número de épocas con parada temprana y reentrena con todo el periodo de ajuste.

    Devuelve (modelo, historial): el historial tiene una fila por época y la fase, "parada" o "final".
    """
    config, device = config or Config(), device or default_device()
    data = WindowData(panel, fold, weather, config, device)
    grid = forecast_grid(fit_period_fold(fold))
    train_origins, valid_origins = split_origins(grid, config.early_stopping_days)
    train_windows = make_windows(panel, subgrid(grid, train_origins), complete_horizon=True)
    valid_windows = make_windows(panel, subgrid(grid, valid_origins), complete_horizon=True)
    all_windows = make_windows(panel, grid, complete_horizon=True)
    print(f"Ventanas: {len(train_windows):,} de entrenamiento, {len(valid_windows):,} de parada temprana y "
          f"{len(all_windows):,} en el reentrenamiento. Dispositivo: {device}", flush=True)

    def state(phase):
        """Ruta del estado guardado de una fase, "parada" o "final"."""
        return None if state_dir is None else Path(state_dir) / f"estado_{phase}.pt"

    n_customers = len(panel.customers)
    _, stopping = fit(data, n_customers, train_windows, config, config.max_epochs, valid_windows, state("parada"),
                      "Parada temprana")
    epochs = min(stopping, key=lambda row: row["validacion"])["epoca"]
    print(f"Mejor época: {epochs}. Se reentrena con todo el periodo de ajuste", flush=True)
    model, final = fit(data, n_customers, all_windows, config, epochs, None, state("final"), "Reentrenamiento")
    history = pd.concat({"parada": pd.DataFrame(stopping), "final": pd.DataFrame(final)}, names=["fase"])
    return model, history.reset_index("fase").reset_index(drop=True)


def predict(model, panel, grid, weather, config=None):
    """Pronóstico en kWh (hogares, orígenes, MAX_STEPS), con NaN fuera del horizonte o sin historia completa.

    grid.fold tiene que ser el pliegue con el que se entrenó: de su periodo de ajuste sale la respuesta al clima.
    """
    config = config or Config()
    data = WindowData(panel, grid.fold, weather, config, next(model.parameters()).device)
    windows = make_windows(panel, grid, complete_horizon=False)
    forecast = np.full((len(panel.customers), len(grid.origins), MAX_STEPS), np.nan)
    column = np.searchsorted(panel.positions(grid.origins), windows.origin)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(windows), config.predict_batch):
            rows = slice(start, start + config.predict_batch)
            ratio = model(**data.inputs(windows, rows)).clamp(min=0).cpu().numpy()  # el consumo no es negativo
            forecast[windows.customer[rows], column[rows]] = ratio * windows.scale[rows, None]
    forecast[:, ~grid.in_horizon] = np.nan
    return forecast


def save_model(path, model, config, customers):
    """Guarda los pesos con la configuración y los hogares, lo necesario para reconstruir el modelo."""
    torch.save({"config": dataclasses.asdict(config), "customers": [int(c) for c in customers],
                "model": model.state_dict()}, path)


def load_model(path, device=None):
    """Lee un modelo de save_model. Devuelve (modelo, configuración)."""
    saved = torch.load(path, map_location=device or default_device(), weights_only=True)
    config = Config(**saved["config"])
    model = LSTMForecaster(len(saved["customers"]), config).to(device or default_device())
    model.load_state_dict(saved["model"])
    return model.eval(), config


def run(fold, allow_test=False, config=None, output_dir=RESULTS_DIR, name="lstm"):
    """Entrena, pronostica y evalúa en un pliegue, y guarda en output_dir las tablas, el modelo y los pronósticos.

    name es el prefijo de los archivos: con otro, una variante no pisa los resultados del modelo.
    """
    config, output_dir = config or Config(), Path(output_dir)
    context = prepare(fold, allow_test=allow_test)
    panel, weather = load_panel(columns=PANEL_COLUMNS), load_weather_features()
    prefix = f"{name}_{fold.name}"
    model, history = train(panel, fold, weather, config, state_dir=output_dir / prefix)
    forecast = predict(model, panel, context.grid, weather, config)
    tables = {**evaluate_forecast(context, forecast), "historial": history}
    save_tables(tables, output_dir, prefix)
    save_model(output_dir / f"{prefix}.pt", model, config, panel.customers)
    save_forecast(output_dir / f"{prefix}_pronostico.npz", forecast, panel, context.grid)
    print(f"Guardado: {output_dir / prefix}.pt y {prefix}_pronostico.npz")
    return tables, model


def dry_run(fold, config):
    """Comprueba los datos, las ventanas y una pasada del modelo sin entrenar, solo con el periodo de ajuste."""
    panel, weather = load_panel(columns=PANEL_COLUMNS), load_weather_features()
    data = WindowData(panel, fold, weather, config, default_device())
    windows = make_windows(panel, forecast_grid(fit_period_fold(fold)), complete_horizon=True)
    model = LSTMForecaster(len(panel.customers), config).to(data.device)
    rows = slice(0, config.batch_size)
    with torch.no_grad():
        loss = weighted_l2(model(**data.inputs(windows, rows)), *data.targets(windows, rows))
    print(f"{len(panel.customers)} hogares, {len(windows):,} ventanas, "
          f"{sum(p.numel() for p in model.parameters()):,} parámetros, dispositivo {data.device}")
    print(f"Pérdida de la media de 7 días en el primer lote: {float(loss):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrena y evalúa el LSTM")
    parser.add_argument("--fold", choices=list(FOLDS), default="validacion")
    parser.add_argument("--confirmo-test", action="store_true",
                        help="Necesario para evaluar en test, que se usa una sola vez (decisiones.md, sección 2)")
    parser.add_argument("--dry-run", action="store_true", help="Comprueba los datos y las ventanas, sin entrenar")
    parser.add_argument("--salida", default=str(RESULTS_DIR), help="Carpeta de resultados")
    parser.add_argument("--nombre", default="lstm", help="Prefijo de los archivos, para no pisar otra variante")
    for f in dataclasses.fields(Config):
        parser.add_argument(f"--{f.name.replace('_', '-')}", type=f.type, default=f.default)
    args = vars(parser.parse_args())
    fold, allow_test, only_check = FOLDS[args.pop("fold")], args.pop("confirmo_test"), args.pop("dry_run")
    output_dir, name = args.pop("salida"), args.pop("nombre")
    if only_check:
        dry_run(fold, Config(**args))
    else:
        tables, _ = run(fold, allow_test, Config(**args), output_dir, name)
        by_day = tables["por_dia"][["mase_mediana", "sesgo_mediana", "sesgo_total"]]
        pd.set_option("display.width", 200)
        print("\nPor día de horizonte (mediana de los hogares):")
        print(by_day.join(tables["energia_diaria"]["error_energia_mediana"]).round(3).to_string())
