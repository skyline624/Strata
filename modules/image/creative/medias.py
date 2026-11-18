from __future__ import annotations
import json, subprocess
from dataclasses import dataclass
from pathlib import Path
from erreurs import ErreurMetier

@dataclass(frozen=True, slots=True)
class Sonde:
    duree_s: float
    largeur: int | None
    hauteur: int | None
    images_par_seconde: float | None
    images: int | None
    audio: bool

    def en_dict(self) -> dict:
        return {
            "duree_s": self.duree_s,
            "largeur": self.largeur,
            "hauteur": self.hauteur,
            "images_par_seconde": self.images_par_seconde,
            "images": self.images,
            "audio": self.audio,
        }

def _executer(commande: list[str], *, entree: bytes | None = None) -> bytes:
    try:
        resultat = subprocess.run(commande, input=entree, capture_output=True, check=False)
    except FileNotFoundError as erreur:
        raise ErreurMetier(
            "ffmpeg_absent", "FFmpeg est introuvable.", action="installer_ffmpeg", details={"commande": commande[0]}
        ) from erreur
    if resultat.returncode != 0:
        raise ErreurMetier(
            "media_illisible",
            "FFmpeg n'a pas pu traiter ce média.",
            details={"commande": commande[0], "sortie": resultat.stderr.decode(errors="replace")[-2000:]},
            action="verifier_le_fichier",
        )
    return resultat.stdout

def sonder(chemin: Path) -> Sonde:
    brut = _executer(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            "-count_packets",
            str(chemin),
        ]
    )
    donnees = json.loads(brut)
    video = next((flux for flux in donnees.get("streams", []) if flux.get("codec_type") == "video"), None)
    audio = any(flux.get("codec_type") == "audio" for flux in donnees.get("streams", []))
    cadence = None
    if video and video.get("avg_frame_rate", "0/0") != "0/0":
        numerateur, denominateur = video["avg_frame_rate"].split("/")
        cadence = float(numerateur) / float(denominateur)
    images = int(video["nb_read_packets"]) if video and video.get("nb_read_packets") else None
    return Sonde(
        duree_s=float(donnees.get("format", {}).get("duration", 0.0)),
        largeur=video.get("width") if video else None,
        hauteur=video.get("height") if video else None,
        images_par_seconde=cadence,
        images=images,
        audio=audio,
    )
