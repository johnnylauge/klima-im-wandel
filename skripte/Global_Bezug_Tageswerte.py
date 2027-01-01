"""
Global (ERA5, Copernicus Climate Pulse): Tageswerte mit Abweichung vom Klimamittel 1961-1990 und 1991-2020.

Grundlage ist dieselbe Tagesdatei wie bei den globalen Grafiken (ERA5_global_tag.txt, Spalten
date, 2t, ano_91-20 - lädt ERA5_Jahresmittel_Balken.py von Climate Pulse):

  1991-2020: die Abweichung von Copernicus selbst (ano_91-20), unverändert.
  1961-1990: Abweichung je Kalendertag zum Mittel 1961-1990 - Verfahren wie bei Europa und Deutschland:
             glatter Jahresgang aus 4 Harmonischen, je Monat so nachgebessert, dass die Monatsmittel
             des Bezugszeitraums genau erhalten bleiben.

Im Kopf jeder Datei steht, wie warm das Klimamittel gegenüber 1850-1900 ist ("# vorindustriell=0.358"):
Mittel der Abweichung zu 1850-1900 (ano_91-20 plus Copernicus-Abstand, angleichung.offset_tag) über den
Bezugszeitraum. Daraus schreibt ERA5_Jahresmittel_Balken.py den Erwärmungstrend seit 1850-1900 in den
Info-Kasten.

Ergebnis: ERA5_global_tag_6190.txt und ERA5_global_tag_9120.txt (date,2t,abw) - die lesen
ERA5_Jahresmittel_Balken.py & Co. mit ERA5_BEZUG=1961-1990 bzw. 1991-2020 (siehe region.py).

Umgebungsvariable:
  ERA5_FOLDER    Ordner mit ERA5_global_tag.txt; hierhin kommen auch die neuen Dateien (auf GitHub _site/daten)
"""

import os
import numpy as np
import pandas as pd

import angleichung

FOLDER = os.environ.get("ERA5_FOLDER", r"C:\Users\rafff\Documents\Wetterdaten\ERA5\Climate_Pulse")
QUELLE = os.path.join(FOLDER, "ERA5_global_tag.txt")
HARMONISCHE = 4
BEZUEGE = (("6190", 1961, 1990), ("9120", 1991, 2020))

if not os.path.exists(QUELLE):
    raise SystemExit(f"{QUELLE} fehlt - zuerst ERA5_Jahresmittel_Balken.py (Global) laufen lassen")
df = pd.read_csv(QUELLE, comment="#", parse_dates=["date"]).dropna(subset=["2t", "ano_91-20"])
df = df.set_index("date").sort_index()
ano = df["ano_91-20"]
ano_pre = ano + angleichung.offset_tag(df.index.to_series(), dict(angleichung.OFFSETS)).to_numpy()
print(f"{QUELLE}: {df.index.min():%d.%m.%Y} bis {df.index.max():%d.%m.%Y}, {len(df)} Tage")

kalender = pd.date_range("2000-01-01", "2000-12-31")                    # Schaltjahr als Kalender
x = 2 * np.pi * np.arange(366) / 366
A = np.column_stack([np.ones(366)] + [f(k * x) for k in range(1, HARMONISCHE + 1) for f in (np.sin, np.cos)])


def klimamittel(reihe, von, bis):
    """Glatter Jahresgang des Bezugszeitraums je Kalendertag (Monat, Tag)."""
    basis = reihe[str(von):str(bis)]
    if len(basis) < len(pd.date_range(f"{von}-01-01", f"{bis}-12-31")):
        raise SystemExit(f"{von}-{bis} nicht vollständig - Klimamittel nicht möglich")
    roh = basis.groupby([basis.index.month, basis.index.day]).mean()
    werte = np.array([roh[(d.month, d.day)] for d in kalender])
    schalt = sum(1 for j in range(von, bis + 1) if pd.Timestamp(f"{j}-01-01").is_leap_year)
    gew = np.where((kalender.month == 2) & (kalender.day == 29), schalt / (bis - von + 1), 1.0)
    koef = np.linalg.lstsq(A * np.sqrt(gew)[:, None], werte * np.sqrt(gew), rcond=None)[0]
    glatt = pd.Series(A @ koef, index=pd.MultiIndex.from_arrays([kalender.month, kalender.day]))
    klima_b = glatt.reindex(pd.MultiIndex.from_arrays([basis.index.month, basis.index.day])).to_numpy()
    korr = pd.Series(basis.to_numpy() - klima_b, index=basis.index).groupby(basis.index.month).mean()
    return glatt + korr.reindex(glatt.index.get_level_values(0)).to_numpy(), korr.abs().max()


for kurz, von, bis in BEZUEGE:
    if kurz == "9120":
        abw = ano                                         # Copernicus-Abweichung zu 1991-2020
        hinweis = "Abweichung von Copernicus Climate Pulse (ano_91-20)"
    else:
        klima, korr = klimamittel(ano, von, bis)
        abw = ano - klima.reindex(pd.MultiIndex.from_arrays([ano.index.month, ano.index.day])).to_numpy()
        hinweis = f"aus ano_91-20, Jahresgang {von}-{bis} (Monatskorrektur höchstens {korr:.3f} K)"
    vor = float(ano_pre[str(von):str(bis)].mean())
    ziel = os.path.join(FOLDER, f"ERA5_global_tag_{kurz}.txt")
    with open(ziel, "w", encoding="utf-8") as f:
        f.write(f"# Tagesmitteltemperatur global (ERA5, Copernicus Climate Pulse); abw = Abweichung vom "
                f"Klimamittel {von}-{bis}, {hinweis}\n")
        f.write(f"# vorindustriell={vor:.4f}  (Klimamittel {von}-{bis} über 1850-1900, K)\n")
        f.write("date,2t,abw\n")
        for d, t, a in zip(df.index, df["2t"].to_numpy(), abw.to_numpy()):
            f.write(f"{d:%Y-%m-%d},{t:.3f},{a:.4f}\n")
    jahr = abw.groupby(abw.index.year).mean()
    print(f"Gespeichert: {ziel} - {von}-{bis} liegt {vor:+.3f} K über 1850-1900; "
          f"Jahresmittel {von}-{bis}: {jahr.loc[von:bis].mean():+.3f} K (soll ≈ 0); "
          f"{jahr.index[-1]}: {jahr.iloc[-1]:+.2f} K")
