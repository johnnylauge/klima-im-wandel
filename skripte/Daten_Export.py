"""
Bereitet die Daten-Downloads der Webseite einheitlich auf:

  1. ERA5-Tageswerte im gleichen Stil wie die anderen TXT-Dateien (Datum, Temperatur in °C,
     Abweichung von 1850-1900) - passend zu den Punktdiagrammen: alle Tage
     (ERA5_global_tageswerte.txt), je Jahreszeit (..._saison_herbst.txt) und je Monat (..._monat_10.txt),
     dazu alle Monate hintereinander (ERA5_global_monatswerte.txt) für die Monatswerte im Abschnitt "Aktuell".
     Für Europa genauso (ERA5_europa_tageswerte..., Bezug 1850-1900), für Deutschland ERA5_de_6190/9120_tageswerte,
     Global mit Bezug 1961-1990 / 1991-2020: ERA5_global_6190/9120_tageswerte.
  2. Zu jeder TXT-Datei *_global_*.txt und ERA5_europa_*.txt (Jahres-, Jahreszeiten-, Monatswerte, Tageswerte,
     Vergleichstabellen) eine CSV-Datei für Excel: Trennzeichen Semikolon, Dezimalkomma,
     UTF-8 mit BOM (damit Excel °C und Umlaute richtig zeigt). Die Kopfzeilen mit # (Quelle,
     Stand, Bezug) stehen als Text in den ersten Zeilen.

Lädt nichts herunter; läuft auf GitHub als letzter Schritt, nachdem alle Grafiken erstellt sind.
  ERA5_FOLDER  Datenordner (dort liegen alle TXT-Dateien)
"""

import os
import re
import glob
import pandas as pd
import angleichung      # Abstand 1991-2020 -> 1850-1900 wie Copernicus (je Tag)

FOLDER = os.environ.get("ERA5_FOLDER", r"C:\Users\rafff\Documents\Wetterdaten\ERA5\Climate_Pulse")
ERA5_ROH = os.path.join(FOLDER, "ERA5_global_tag.txt")          # Original von Climate Pulse
ERA5_TAGE = os.path.join(FOLDER, "ERA5_global_tageswerte.txt")

# Vorindustrielle Offsets je Monat (1991-2020 -> 1850-1900), wie in den ERA5-Skripten
MONTHLY_OFFSETS = dict(angleichung.OFFSETS)      # Copernicus, siehe angleichung.py

ZAHL = re.compile(r"^[+-]?\d+\.\d+$")


# =========================================================
# 1. ERA5-Tageswerte im einheitlichen Stil
# =========================================================
MONATE = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli",
          "August", "September", "Oktober", "November", "Dezember"]
JAHRESZEITEN = {"fruehling": ("Frühling", [3, 4, 5]), "sommer": ("Sommer", [6, 7, 8]),
                "herbst": ("Herbst", [9, 10, 11]), "winter": ("Winter", [12, 1, 2])}


def schreibe_tage(daten, datei, titel, stand, gebiet="Global (ERA5, Copernicus Climate Pulse)", bezug="1850-1900"):
    with open(datei, "w", encoding="utf-8") as f:
        f.write(f"# Tagesmitteltemperatur{titel} – {gebiet}\n"
                f"# Abweichung bezogen auf {bezug}\n"
                f"# Stand: {stand:%d.%m.%Y}\n"
                "#\n"
                f"{'Datum':>10}  {'Temp_°C':>8}  {'Abw_K':>6}\n")
        for d, t, a in zip(daten["date"], daten["2t"], daten["abw"]):
            f.write(f"{d:%d.%m.%Y}  {t:>8.3f}  {a:>+6.3f}\n")


def tage_je_zeitraum(tage, basis, gebiet, bezug):
    """Alle Tage (zu den Jahres-Punktdiagrammen) sowie nur die Tage je Jahreszeit und je Monat."""
    stand = tage["date"].max()
    schreibe_tage(tage, basis + ".txt", "", stand, gebiet, bezug)
    for datei, (name, monate) in JAHRESZEITEN.items():
        schreibe_tage(tage[tage["date"].dt.month.isin(monate)], f"{basis}_saison_{datei}.txt", f" {name}",
                      stand, gebiet, bezug)
    for m, name in enumerate(MONATE, start=1):
        schreibe_tage(tage[tage["date"].dt.month == m], f"{basis}_monat_{m:02d}.txt", f" {name}",
                      stand, gebiet, bezug)
    print(f"Tageswerte {os.path.basename(basis)} (gesamt, je Jahreszeit, je Monat) gespeichert")


def schreibe_monate(tage, datei, gebiet="Global (ERA5, Copernicus Climate Pulse)", bezug="1850-1900"):
    """Alle Monate seit 1940 hintereinander (zu den Monatswerten im Abschnitt "Aktuell"):
    Mittel aus den Tageswerten, Rang unter allen gleichen Kalendermonaten, Zahl der Tage."""
    t = tage.assign(jahr=tage["date"].dt.year, monat=tage["date"].dt.month)
    m = t.groupby(["jahr", "monat"]).agg(temp=("2t", "mean"), abw=("abw", "mean"), tage=("2t", "size"),
                                         letzter=("date", "max")).reset_index()
    m["rang"] = m.groupby("monat")["abw"].rank(ascending=False, method="min").astype(int)
    stand = tage["date"].max()
    with open(datei, "w", encoding="utf-8") as f:
        f.write(f"# Monatsmitteltemperatur – {gebiet}\n"
                f"# Abweichung bezogen auf {bezug}; Rang unter allen gleichen Monaten seit {m['jahr'].min()}\n"
                f"# Stand: {stand:%d.%m.%Y}\n"
                "#\n"
                f"{'Jahr':>4}  {'Monat':>5}  {'Temp_°C':>8}  {'Abw_K':>6}  {'Rang':>4}  {'Tage':>4}  letzter_Tag\n")
        for z in m.itertuples():
            f.write(f"{z.jahr:>4}  {z.monat:>5}  {z.temp:>8.3f}  {z.abw:>+6.3f}  {z.rang:>4}  {z.tage:>4}  {z.letzter:%d.%m.%Y}\n")
    print(f"Monatswerte gespeichert: {datei}")


# Global: Climate Pulse, Abweichung zu 1991-2020 plus Offset -> 1850-1900
if os.path.exists(ERA5_ROH):
    tage = pd.read_csv(ERA5_ROH, comment="#", parse_dates=["date"])
    tage["abw"] = tage["ano_91-20"] + angleichung.offset_tag(tage["date"], MONTHLY_OFFSETS)
    tage_je_zeitraum(tage, os.path.splitext(ERA5_TAGE)[0], "Global (ERA5, Copernicus Climate Pulse)", "1850-1900")
    schreibe_monate(tage, os.path.join(FOLDER, "ERA5_global_monatswerte.txt"))
else:
    print(f"Hinweis: {ERA5_ROH} fehlt - keine globalen ERA5-Tageswerte")

# Global mit Bezug 1961-1990 und 1991-2020 (von Global_Bezug_Tageswerte.py berechnet)
for kurz, bezug in (("6190", "1961-1990"), ("9120", "1991-2020")):
    quelle = os.path.join(FOLDER, f"ERA5_global_tag_{kurz}.txt")
    if os.path.exists(quelle):
        tage = pd.read_csv(quelle, comment="#", parse_dates=["date"])
        tage_je_zeitraum(tage, os.path.join(FOLDER, f"ERA5_global_{kurz}_tageswerte"),
                         "Global (ERA5, Copernicus Climate Pulse)", bezug)

# Europa: Bezug 1850-1900 (von Europa_Tageswerte.py berechnet); ältere Bezüge, falls vorhanden
for kurz, bezug, stamm in (("1850", "1850-1900", "ERA5_europa"), ("6190", "1961-1990", "ERA5_europa_6190"),
                           ("9120", "1991-2020", "ERA5_europa_9120")):
    quelle = os.path.join(FOLDER, f"ERA5_europa_tag_{kurz}.txt")
    if os.path.exists(quelle):
        tage = pd.read_csv(quelle, comment="#", parse_dates=["date"])
        tage_je_zeitraum(tage, os.path.join(FOLDER, f"{stamm}_tageswerte"),
                         "Europa (Land, ERA5, Copernicus Climate Data Store)", bezug)

# Deutschland: Bezug 1961-1990 und 1991-2020 (von Deutschland_Tageswerte.py berechnet)
for kurz, bezug in (("6190", "1961-1990"), ("9120", "1991-2020")):
    quelle = os.path.join(FOLDER, f"ERA5_de_tag_{kurz}.txt")
    if os.path.exists(quelle):
        tage = pd.read_csv(quelle, comment="#", parse_dates=["date"])
        tage_je_zeitraum(tage, os.path.join(FOLDER, f"ERA5_de_{kurz}_tageswerte"),
                         "Deutschland (ERA5, Gebietsmittel, Copernicus Climate Data Store)", bezug)


# =========================================================
# 2. CSV für Excel zu jeder TXT-Datei
# =========================================================
def als_csv(txt):
    zeilen = open(txt, encoding="utf-8").read().splitlines()
    if not zeilen or not zeilen[0].startswith("# "):
        return False                                    # keine eigene TXT (z. B. Originaldatei)
    aus = []
    for z in zeilen:
        if z.startswith("#"):
            text = z.lstrip("#").strip()
            aus.append('"' + text.replace('"', '""') + '"' if text else "")
        elif z.strip():
            teile = z.split()
            aus.append(";".join(t.lstrip("+").replace(".", ",") if ZAHL.match(t) else t for t in teile))
    csv = os.path.splitext(txt)[0] + ".csv"
    with open(csv, "w", encoding="utf-8-sig", newline="") as f:
        f.write("\r\n".join(aus) + "\r\n")
    return True


anzahl = 0
ROHDATEIEN = {"ERA5_global_tag.txt", "ERA5_europa_tag.txt", "ERA5_europa_tag_1850.txt",
              "ERA5_europa_tag_6190.txt", "ERA5_europa_tag_9120.txt",
              "ERA5_de_tag_6190.txt", "ERA5_de_tag_9120.txt",
              "ERA5_global_tag_6190.txt", "ERA5_global_tag_9120.txt"}
for txt in sorted(glob.glob(os.path.join(FOLDER, "*_global_*.txt")) + glob.glob(os.path.join(FOLDER, "ERA5_europa_*.txt")) + glob.glob(os.path.join(FOLDER, "ERA5_de_*.txt"))
                  + glob.glob(os.path.join(FOLDER, "NINO34_*.txt"))
                  + [t for t in glob.glob(os.path.join(FOLDER, "MEER_*.txt")) if not t.endswith("_roh.txt")]):
    if os.path.basename(txt) in ROHDATEIEN:              # Rohdaten (CSV mit Komma), keine eigene Tabelle
        continue
    anzahl += als_csv(txt)
print(f"{anzahl} CSV-Dateien geschrieben in:\n{FOLDER}")
