import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import math

# -----------------------------
# PARÁMETROS DE ENTRADA
# -----------------------------
lat = 4.71  # Bogotá
lon = -74.07
tz_offset = -5.0  # America/Bogota (UTC-5, sin DST)
date = datetime(2025, 3, 21)  # equinoccio

panel_tilt = 20.0  # grados desde horizontal
panel_azimuth = 180.0  # 180 = Sur
panel_area = 1.5  # m²
eff_ref = 0.18  # eficiencia referencia (STC)
gamma = -0.004  # coef. térmico (por °C)
NOCT = 45.0  # °C (800 W/m2, 20°C amb, 1 m/s)
T_ref = 25.0  # °C
T_amb = 25.0  # °C ambiente (constante simple)
albedo = 0.2

# -----------------------------
# AUXILIARES
# -----------------------------
DEG2RAD = math.pi / 180.0
RAD2DEG = 180.0 / math.pi


def day_of_year(d: datetime) -> int:
    return d.timetuple().tm_yday


def declination_rad(n: int) -> float:
    # Cooper
    return (23.45 * math.sin(DEG2RAD * (360.0 * (284 + n) / 365.0))) * DEG2RAD


def equation_of_time_minutes(n: int) -> float:
    # Aproximación tipo Spencer/Cooper
    B = DEG2RAD * (360.0 * (n - 81) / 364.0)
    return 9.87 * math.sin(2 * B) - 7.53 * math.cos(B) - 1.5 * math.sin(B)


def solar_time_correction_minutes(
    lon_deg: float, tz_offset_hours: float, eot_min: float
) -> float:
    L_st = 15.0 * tz_offset_hours
    return 4.0 * (L_st - lon_deg) + eot_min


def hour_angle_rad(local_solar_time_hours: float) -> float:
    return DEG2RAD * 15.0 * (local_solar_time_hours - 12.0)


def solar_position(
    lat_deg: float, lon_deg: float, dt_clock: datetime
) -> tuple[float, float, float]:
    """
    Retorna (altitud_deg, azimut_deg, cosZ).
    Azimut: 0=N, 90=E, 180=S, 270=O.
    """
    n = day_of_year(dt_clock)
    delta = declination_rad(n)
    eot = equation_of_time_minutes(n)

    # Hora local civil -> Hora solar
    clock_hours = dt_clock.hour + dt_clock.minute / 60.0 + dt_clock.second / 3600.0
    tc = solar_time_correction_minutes(lon_deg, tz_offset, eot)
    lst = clock_hours + tc / 60.0  # Local Solar Time (h)

    h = hour_angle_rad(lst)
    latr = lat_deg * DEG2RAD

    # Altitud
    sin_alt = math.sin(latr) * math.sin(delta) + math.cos(latr) * math.cos(
        delta
    ) * math.cos(h)
    sin_alt = max(min(sin_alt, 1.0), -1.0)
    alt = math.asin(sin_alt)

    # Azimut (0=N; horario)
    cos_az = (math.sin(delta) - math.sin(latr) * math.sin(alt)) / (
        math.cos(latr) * math.cos(alt) + 1e-12
    )
    cos_az = max(min(cos_az, 1.0), -1.0)
    az = math.acos(cos_az)
    if math.sin(h) > 0:
        az = 2 * math.pi - az

    alt_deg = alt * RAD2DEG
    az_deg = az * RAD2DEG
    cosZ = math.cos((90.0 - alt_deg) * DEG2RAD)
    return alt_deg, az_deg, max(cosZ, 0.0)


def haurwitz_clear_sky_ghi(cosZ: float) -> float:
    if cosZ <= 0:
        return 0.0
    return 1098.0 * cosZ * math.exp(-0.059 / max(cosZ, 1e-6))


def incidence_cos(
    alt_deg: float, sol_az_deg: float, tilt_deg: float, surf_az_deg: float
) -> float:
    beta = tilt_deg * DEG2RAD
    gamma = surf_az_deg * DEG2RAD
    alt = alt_deg * DEG2RAD
    azs = sol_az_deg * DEG2RAD
    cos_theta = math.sin(alt) * math.cos(beta) + math.cos(alt) * math.sin(
        beta
    ) * math.cos(azs - gamma)
    return max(cos_theta, 0.0)


def cell_temperature_noct(poa: float, Tamb_C: float, noct_C: float) -> float:
    # Tcell = Tamb + (NOCT - 20)/800 * POA
    return Tamb_C + (noct_C - 20.0) / 800.0 * poa


# -----------------------------
# SIMULACIÓN
# -----------------------------
dt_min = 10  # paso
times = [date + timedelta(minutes=i * dt_min) for i in range(int(24 * 60 / dt_min))]

altitudes = []
powers = []
ghi_list = []

for t in times:
    alt, az, cosZ = solar_position(lat, lon, t)
    if cosZ <= 0:
        altitudes.append(0.0)
        powers.append(0.0)
        ghi_list.append(0.0)
        continue

    # GHI claro y partición simple
    GHI = haurwitz_clear_sky_ghi(cosZ)
    DHI = 0.10 * GHI
    DNI = max((GHI - DHI) / max(cosZ, 1e-6), 0.0)

    # POA: haz + difusa isotrópica + suelo reflejado
    cos_inc = incidence_cos(alt, az, panel_tilt, panel_azimuth)
    beta = panel_tilt * DEG2RAD

    I_b = DNI * cos_inc
    I_d = DHI * (1 + math.cos(beta)) / 2.0
    I_r = albedo * GHI * (1 - math.cos(beta)) / 2.0
    POA = max(I_b + I_d + I_r, 0.0)

    # Temperatura de celda y eficiencia efectiva
    Tcell = cell_temperature_noct(POA, T_amb, NOCT)
    eff = max(eff_ref * (1.0 + gamma * (Tcell - T_ref)), 0.0)

    P = POA * panel_area * eff  # W
    altitudes.append(alt)
    powers.append(P)
    ghi_list.append(GHI)

# Energía diaria (kWh)
# Integración trapezoidal sobre horas: dx = dt_min/60 h
hours = np.arange(len(powers)) * (dt_min / 60.0)
energy_Wh = np.trapz(powers, x=hours)  # Wh
energy_kWh = energy_Wh / 1000.0
print(f"Energía diaria generada: {energy_kWh:.2f} kWh")

# -----------------------------
# GRÁFICAS
# -----------------------------
plt.figure(figsize=(11, 6))
plt.plot(times, altitudes, label="Altitud solar (°)")
plt.title("Altitud solar vs hora")
plt.ylabel("Altitud (°)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(11, 6))
plt.plot(times, powers, label="Potencia (W)")
plt.title("Potencia generada vs hora")
plt.ylabel("Potencia (W)")
plt.xlabel("Hora del día")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
