"""
Gemeinsame Einstellungen für die Region der ERA5-Grafiken (global oder Europa).

Die ERA5-Skripte lesen hier, für welches Gebiet sie rechnen. Gesteuert wird das über
Umgebungsvariablen (auf GitHub in der Steuerdatei, lokal z. B. per "set ERA5_REGION=europa"):

  ERA5_REGION   "global" (Standard), "europa" oder "deutschland"
  ERA5_BEZUG    Global und Europa: "1850-1900" (Standard), "1961-1990" oder "1991-2020"
                Deutschland: "1991-2020" (Standard) oder "1961-1990"

Global:  Tageswerte von Copernicus Climate Pulse, Abweichung bezogen auf 1850-1900.
         Mit ERA5_BEZUG 1961-1990 oder 1991-2020: Global_Bezug_Tageswerte.py rechnet aus denselben
         Tageswerten die Abweichung zu diesem Klimamittel (ERA5_global_tag_6190/9120.txt).
Europa:  Tagesmittel aus ERA5 über die Landflächen 34-72° N, 25° W-40° E (Europa-Gebiet von C3S):
         1940 bis heute vom PC (startdaten/Europa_Land_Tag.txt), die neuesten Tage täglich aus dem
         Climate Data Store (Europa_Download.py). Europa_Tageswerte.py rechnet daraus die Abweichung:
         zum Klimamittel 1991-2020 plus 1,43 K = Abweichung von 1850-1900, wie Copernicus.
Deutschland: Gebietsmittel aus ERA5 innerhalb der Landesgrenze (Flächenanteile der Gitterzellen),
         1940 bis heute vom PC (startdaten/Deutschland_Tag.txt) plus täglicher Download;
         Deutschland_Tageswerte.py rechnet die Abweichung zu 1961-1990 und 1991-2020.

EUROPA steht für "regionale Reihe" (Europa oder Deutschland): Jahresmittel ohne 29. Februar,
laufende Zeiträume in °C hochgerechnet. DEUTSCHLAND ist nur bei Deutschland wahr.
BEZUGSREIHE: Tageswerte mit fertiger Abweichung zum gewählten Bezug (Europa, Deutschland und
Global mit 1961-1990 bzw. 1991-2020) - kein eigener Download, keine Umrechnung auf 1850-1900.
GLOBALBEZUG ist nur bei Global mit 1961-1990 oder 1991-2020 wahr.
"""

import os


def dz(v, fmt=".2f"):
    """Zahl in deutscher Schreibweise für Grafiktexte: Komma statt Punkt, echtes Minus."""
    return format(v, fmt).replace(".", ",").replace("-", "−")

REGION = os.environ.get("ERA5_REGION", "global").strip().lower()
if REGION not in ("global", "europa", "deutschland"):
    raise ValueError(f"ERA5_REGION '{REGION}' unbekannt - möglich: global, europa, deutschland")
DEUTSCHLAND = REGION == "deutschland"
EUROPA = REGION in ("europa", "deutschland")          # regionale Reihe (siehe oben)
GLOBALBEZUG = False

if DEUTSCHLAND:
    BEZUG = os.environ.get("ERA5_BEZUG", "1991-2020").strip()
    if BEZUG not in ("1961-1990", "1991-2020"):
        raise ValueError(f"ERA5_BEZUG '{BEZUG}' unbekannt - bei Deutschland möglich: 1961-1990, 1991-2020")
    GEBIET = "Deutschland"
    DATENNAME = "ERA5, Copernicus Climate Data Store, Gebietsmittel innerhalb der Landesgrenze"
    KURZ = BEZUG[2:4] + BEZUG[7:9]                     # "6190" oder "9120"
    STAMM = f"ERA5_de_{KURZ}"                          # z. B. ERA5_de_9120_jahreswerte
    UNTERTITEL = f"Abweichung vom Klimamittel {BEZUG}"
    TAG_DATEI = f"ERA5_de_tag_{KURZ}.txt"
    FUSS = ("Datenquelle: ERA5, C3S/ECMWF (Climate Data Store) · CC BY 4.0 · eigene Berechnung\n"
            "Deutschland: Gebietsmittel innerhalb der Landesgrenze (Flächenanteile der 0,25°-Gitterzellen)")
elif EUROPA:
    BEZUG = os.environ.get("ERA5_BEZUG", "1850-1900").strip()
    if BEZUG not in ("1850-1900", "1961-1990", "1991-2020"):
        raise ValueError(f"ERA5_BEZUG '{BEZUG}' unbekannt - möglich: 1850-1900, 1961-1990, 1991-2020")
    GEBIET = "Europa (Land)"
    DATENNAME = "ERA5, Copernicus Climate Data Store, Landflächen"
    if BEZUG == "1850-1900":
        KURZ = "1850"
        STAMM = "ERA5_europa"                          # Dateinamen, z. B. ERA5_europa_jahreswerte
        UNTERTITEL = "Abweichung von der vorindustriellen Zeit (1850-1900)"
    else:
        KURZ = BEZUG[2:4] + BEZUG[7:9]                 # "6190" oder "9120"
        STAMM = f"ERA5_europa_{KURZ}"
        UNTERTITEL = f"Abweichung vom Klimamittel {BEZUG} · Landflächen"
    TAG_DATEI = f"ERA5_europa_tag_{KURZ}.txt"          # Tageswerte mit Abweichung zu diesem Bezug
    FUSS = ("Datenquelle: Copernicus Climate Change Service (C3S) · ERA5 · CC BY 4.0 · eigene Berechnung\n"
            "Landfläche 25°W–40°E, 34°–72°N · 1850-1900 = 1991-2020 − 1,43 K (wie Copernicus)"
            if BEZUG == "1850-1900" else
            "Datenquelle: ERA5, C3S/ECMWF (Climate Data Store) · CC BY 4.0 · eigene Berechnung\n"
            "Europa: Landflächen 34–72° N, 25° W–40° E")
else:
    BEZUG = os.environ.get("ERA5_BEZUG", "1850-1900").strip() or "1850-1900"
    if BEZUG not in ("1850-1900", "1961-1990", "1991-2020"):
        raise ValueError(f"ERA5_BEZUG '{BEZUG}' unbekannt - möglich: 1850-1900, 1961-1990, 1991-2020")
    GEBIET = "Global"
    DATENNAME = "ERA5, Copernicus Climate Pulse"
    if BEZUG == "1850-1900":
        KURZ = ""
        STAMM = "ERA5_global"
        TAG_DATEI = "ERA5_global_tag.txt"
        UNTERTITEL = "Abweichung von der vorindustriellen Zeit (1850-1900)"
    else:
        GLOBALBEZUG = True
        KURZ = BEZUG[2:4] + BEZUG[7:9]                 # "6190" oder "9120"
        STAMM = f"ERA5_global_{KURZ}"                  # z. B. ERA5_global_9120_jahreswerte
        TAG_DATEI = f"ERA5_global_tag_{KURZ}.txt"      # von Global_Bezug_Tageswerte.py
        UNTERTITEL = f"Abweichung vom Klimamittel {BEZUG}"
    FUSS = ("Datenquelle: Copernicus Climate Pulse (ERA5), C3S/ECMWF · CC BY 4.0\n"
            "https://pulse.climate.copernicus.eu/ · eigene Berechnung")

BEZUGSREIHE = EUROPA or GLOBALBEZUG                    # Abweichung steht fertig in der Tagesdatei

# 1,5-K-Grenze nur beim vorindustriellen Bezug sinnvoll
MIT_1_5 = not BEZUGSREIHE


def anpassen_tage(df):
    """Europa, Deutschland, Global mit Bezug: Spalte 'abw' (Abweichung zum gewählten Bezug) unter dem
    Namen der globalen Spalte bereitstellen, damit die Skripte unverändert weiterrechnen."""
    if BEZUGSREIHE and "abw" in df.columns:
        df = df.rename(columns={"abw": "ano_91-20"})
    return df


def ohne_schalttag(df):
    """Europa: Jahresmittel wie Copernicus ohne 29. Februar (sonst liegen Schaltjahre in °C rund
    0,02 K zu tief). Global bleibt alles wie bei Climate Pulse."""
    if EUROPA:
        df = df[~((df["date"].dt.month == 2) & (df["date"].dt.day == 29))]
    return df


def temp_info(tabelle, jahr, unvollstaendig):
    """Temperatur für den Info-Kasten. Europa, laufender Zeitraum: Der bisherige Mittelwert hängt
    stark von der Jahreszeit ab (Jan.-Okt. ist viel wärmer als das ganze Jahr). Deshalb wird er
    über die bisherige Abweichung aufs ganze Jahr hochgerechnet: Abweichung + mittlerer Abstand
    Temperatur - Abweichung der vollständigen Zeiträume."""
    z = tabelle.loc[jahr]
    if not (EUROPA and unvollstaendig):
        return f"{dz(z['temp'], '.2f')} °C"
    voll = tabelle.drop(jahr)
    abstand = float((voll["temp"] - voll["anomaly"]).median())
    return f"≈ {dz(z['anomaly'] + abstand, '.2f')} °C (hochgerechnet)"


def temp_hover(tabelle, jahr, laufend_jahr):
    """Temperatur für die Maus-Anzeige der Webseite; Europa, laufender Zeitraum: hochgerechnet
    (ca=True, die Webseite zeigt dann "≈")."""
    z = tabelle.loc[jahr]
    if EUROPA and laufend_jahr is not None and jahr == laufend_jahr:
        voll = tabelle.drop(jahr)
        abstand = float((voll["temp"] - voll["anomaly"]).median())
        return dict(temp=round(float(z["anomaly"] + abstand), 3), ca=True)
    return dict(temp=round(float(z["temp"]), 3))


def vorindustriell(datei):
    """Global mit Bezug: wie weit das Klimamittel über 1850-1900 liegt (steht im Kopf der Tagesdatei,
    '# vorindustriell=0.358'); sonst None."""
    if not GLOBALBEZUG or not os.path.exists(datei):
        return None
    with open(datei, encoding="utf-8") as f:
        for zeile in f:
            if not zeile.startswith("#"):
                break
            if "vorindustriell=" in zeile:
                return float(zeile.split("vorindustriell=")[1].split()[0])
    return None
