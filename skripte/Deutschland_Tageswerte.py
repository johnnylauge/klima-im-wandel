"""
Deutschland (Gebietsmittel innerhalb der Landesgrenze): Tageswerte für die ERA5-Grafikskripte aufbereiten.

Quellen (gleiches Format: datum;tmittel;gitterpunkte):
  1. startdaten/Deutschland_Tag.txt      - die Reihe vom PC (Global_Test_Auswertung.py, 1940 bis zuletzt geladen)
  2. DE_DATEN/Deutschland_Tag.txt        - die neuesten Tage, täglich von Europa_Download.py
                                           (DOWNLOAD_GEBIET=deutschland) aus dem Climate Data Store
Wo sich beide überschneiden, gilt der Download (neuer).

Abweichung je Kalendertag zum Klimamittel 1961-1990 bzw. 1991-2020 - Verfahren wie bei Europa:
glatter Jahresgang aus 4 Harmonischen, je Monat so nachgebessert, dass die Monatsmittel des
Bezugszeitraums genau erhalten bleiben. Ein Bezug auf 1850-1900 ist mit ERA5 (ab 1940) nicht möglich.

Ergebnis: ERA5_de_tag_6190.txt und ERA5_de_tag_9120.txt (date,2t,abw) - die lesen ERA5_Jahresmittel_Balken.py
& Co. mit ERA5_REGION=deutschland und ERA5_BEZUG=1961-1990 bzw. 1991-2020 (siehe region.py).

Abgleich mit dem DWD-Gebietsmittel: auf dem PC mit Deutschland_DWD_Vergleich.py (1940-03/2026:
Jahresabweichungen zu 1991-2020 im Mittel 0,00 K Unterschied, Streuung 0,12 K, Korrelation 0,993).

Umgebungsvariablen:
  ERA5_FOLDER    hierhin kommen die ERA5_de_tag_*.txt (auf GitHub _site/daten)
  DE_DATEN       Ordner des täglichen Downloads (auf GitHub deutschland_daten)
"""

import os
import numpy as np
import pandas as pd

HIER = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.environ.get("ERA5_FOLDER", r"C:\Users\rafff\Documents\Wetterdaten\ERA5\Copernicus\Deutschland")
DATEN = os.environ.get("DE_DATEN", FOLDER)
STARTDATEN = os.path.join(HIER, "..", "startdaten")
HARMONISCHE = 4
BEZUEGE = (("6190", 1961, 1990), ("9120", 1991, 2020))


def lies(pfad):
    return pd.read_csv(pfad, sep=";", parse_dates=["datum"], index_col="datum")["tmittel"].dropna()


# ---------------------------------------------------------
# Tagesreihe zusammenführen
# ---------------------------------------------------------
teile = []
for o in dict.fromkeys([STARTDATEN, FOLDER, DATEN]):          # spätere Ordner haben Vorrang
    p = os.path.join(o, "Deutschland_Tag.txt")
    if os.path.exists(p):
        s = lies(p)
        print(f"{p}: {s.index.min():%d.%m.%Y} bis {s.index.max():%d.%m.%Y}, {len(s)} Tage")
        teile.append(s)
if not teile:
    raise SystemExit("Keine Deutschland-Tagesreihe gefunden (startdaten/Deutschland_Tag.txt)")
reihe = pd.concat(teile)
reihe = reihe[~reihe.index.duplicated(keep="last")].sort_index()
luecken = pd.date_range(reihe.index.min(), reihe.index.max()).difference(reihe.index)
if len(luecken):
    print(f"Hinweis: {len(luecken)} Tage fehlen, z. B. {', '.join(f'{d:%d.%m.%Y}' for d in luecken[:5])}"
          " - der Download füllt sie (ab 1.1.2026)")
    # Lücke am Stück (z. B. Februar 2026, solange der Download ihn noch nicht hat): die Grafiken
    # sollen nicht über fehlende Tage mitteln, deshalb endet die Reihe vor der ersten Lücke ab 2026
    erste = luecken[luecken >= pd.Timestamp("2026-01-01")]
    if len(erste):
        reihe = reihe[:erste[0] - pd.Timedelta(days=1)]
        print(f"Reihe endet bis zur Lücke am {reihe.index.max():%d.%m.%Y}")

kalender = pd.date_range("2000-01-01", "2000-12-31")                    # Schaltjahr als Kalender
x = 2 * np.pi * np.arange(366) / 366
A = np.column_stack([np.ones(366)] + [f(k * x) for k in range(1, HARMONISCHE + 1) for f in (np.sin, np.cos)])
tage_je_monat = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

for kurz, von, bis in BEZUEGE:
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
    klima = glatt + korr.reindex(glatt.index.get_level_values(0)).to_numpy()
    monat = basis.groupby(basis.index.month).mean()
    print(f"Klimamittel {von}-{bis}: {np.average(monat, weights=tage_je_monat):.3f} °C "
          f"(Monatskorrektur höchstens {korr.abs().max():.3f} K)")

    abw = reihe - klima.reindex(pd.MultiIndex.from_arrays([reihe.index.month, reihe.index.day])).to_numpy()
    ziel = os.path.join(FOLDER, f"ERA5_de_tag_{kurz}.txt")
    os.makedirs(FOLDER, exist_ok=True)
    with open(ziel, "w", encoding="utf-8") as f:
        f.write("# Tagesmitteltemperatur Deutschland (ERA5, Gebietsmittel innerhalb der Landesgrenze); "
                f"abw = Abweichung vom Klimamittel {von}-{bis}\n")
        f.write("date,2t,abw\n")
        for d, t, a in zip(reihe.index, reihe.to_numpy(), abw.to_numpy()):
            f.write(f"{d:%Y-%m-%d},{t:.4f},{a:.4f}\n")
    print(f"Gespeichert: {ziel} ({reihe.index.min():%d.%m.%Y} bis {reihe.index.max():%d.%m.%Y})")

    # Kontrolle: die letzten Monate
    letzte = abw[abw.index >= abw.index.max() - pd.offsets.MonthBegin(4)]
    zeilen = [f"{m.strftime('%m/%Y')} {reihe[w.index].mean():6.2f} °C {w.mean():+.2f} K"
              for m, w in letzte.groupby(letzte.index.to_period("M"))]
    print("  " + " | ".join(zeilen))
