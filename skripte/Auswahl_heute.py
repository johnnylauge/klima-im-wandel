"""
Welche Monats- und Jahreszeitengrafiken muss der tägliche Lauf heute neu zeichnen?

Neu gezeichnet wird nur, was neue Daten bekommen haben kann: die Monate der letzten 10 Tage
(ERA5 kommt mit Verzug - Climate Pulse etwa 2 Tage, Europa und Deutschland etwa 6 Tage) und
die Jahreszeiten, zu denen diese Monate gehören. Die Jahresgrafiken zeichnet der Lauf ohnehin
jedes Mal. Alle anderen Grafiken bleiben vom letzten Lauf stehen (sie liegen im Speicher).

Alles wird neu gezeichnet, wenn
  - beim manuellen Start "alles neu" angekreuzt ist (ALLES_NEU=true),
  - Sonntag ist (wöchentlicher Komplettlauf: holt nachträgliche Korrekturen von Copernicus mit),
  - sich Skripte, Startdaten, Pakete oder der Ablauf seit dem letzten Komplettlauf geändert haben
    (Fingerabdruck in voll_stand.txt) - also automatisch nach jedem Hochladen neuer Dateien.

Ausgabe für $GITHUB_ENV: WAHL_MONATE, WAHL_JAHRESZEITEN, WAHL_PUNKTE (auch für die Linien),
VOLL (ja/nein) und STAND_HASH.
"""
import glob
import hashlib
import os
from datetime import datetime, timedelta, timezone

HIER = os.path.dirname(os.path.abspath(__file__))
PROJEKT = os.path.join(HIER, "..")
FOLDER = os.environ.get("ERA5_FOLDER", os.path.join(PROJEKT, "_site", "daten"))
MERKER = os.path.join(FOLDER, "voll_stand.txt")
TAGE_ZURUECK = 10
JAHRESZEITEN = {"Frühling": (3, 4, 5), "Sommer": (6, 7, 8), "Herbst": (9, 10, 11), "Winter": (12, 1, 2)}

# Fingerabdruck aller Dateien, die das Aussehen oder den Inhalt der Grafiken bestimmen
dateien = sorted(glob.glob(os.path.join(PROJEKT, "skripte", "*.py"))
                 + glob.glob(os.path.join(PROJEKT, "startdaten", "*"))
                 + [os.path.join(PROJEKT, "requirements.txt"),
                    os.path.join(PROJEKT, ".github", "workflows", "taeglich.yml")])
h = hashlib.sha256()
for p in dateien:
    if os.path.isfile(p):
        h.update(os.path.basename(p).encode())
        with open(p, "rb") as f:
            h.update(f.read())
stand = h.hexdigest()[:16]

alt = open(MERKER, encoding="utf-8").read().strip() if os.path.exists(MERKER) else ""
heute = datetime.now(timezone.utc).date()
gruende = []
if os.environ.get("ALLES_NEU", "").lower() in ("true", "1", "ja"):
    gruende.append("manuell 'alles neu'")
if heute.weekday() == 6:
    gruende.append("Sonntag (wöchentlicher Komplettlauf)")
if alt != stand:
    gruende.append("Dateien geändert seit dem letzten Komplettlauf" if alt else "noch kein Komplettlauf gespeichert")

if gruende:
    monate = list(range(1, 13))
    zeiten = list(JAHRESZEITEN)
else:
    monate = sorted({(heute - timedelta(days=d)).month for d in range(TAGE_ZURUECK + 1)})
    zeiten = [n for n, ms in JAHRESZEITEN.items() if any(m in ms for m in monate)]

print(f"WAHL_MONATE={','.join(map(str, monate))}")
print(f"WAHL_JAHRESZEITEN={','.join(zeiten)}")
print(f"WAHL_PUNKTE={','.join(['Jahr'] + zeiten + [str(m) for m in monate])}")
print(f"VOLL={'ja' if gruende else 'nein'}")
print(f"STAND_HASH={stand}")

# Protokoll (geht auf stderr, damit es nicht in $GITHUB_ENV landet)
import sys
print(("Komplettlauf: " + "; ".join(gruende)) if gruende else
      f"Teillauf: Monate {monate}, Jahreszeiten {zeiten}", file=sys.stderr)
