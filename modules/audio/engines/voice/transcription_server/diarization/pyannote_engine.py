"""Adaptateur du pipeline de diarization pyannote.audio.

pyannote et torch sont importes paresseusement, a l'interieur de
`load_pyannote_engine` : la classe reste importable sans l'extra `gpu` ni
token, ce qui permet aux tests de conformite de signature de tourner sur
Windows.
"""

import logging

import numpy as np

from transcription_server.audio import SAMPLE_RATE
from transcription_server.diarization.engine import DiarizationSegments, SpeakerEmbedding
from transcription_server.domain import SpeakerSegment
from transcription_server.speakers import embedding_model_id

logger = logging.getLogger(__name__)


def _clean_speech_durations(segments: list[SpeakerSegment]) -> dict[str, float]:
    """Duree de parole sans autre locuteur, sans compter deux fois un intervalle."""
    events = []
    for segment in segments:
        if segment.end > segment.start:
            events.extend(((segment.start, segment.speaker, 1),
                           (segment.end, segment.speaker, -1)))
    active: dict[str, int] = {}
    durations: dict[str, float] = {}
    previous = 0.0
    for instant, label, delta in sorted(events):
        if len(active) == 1:
            speaker = next(iter(active))
            durations[speaker] = durations.get(speaker, 0.0) + instant - previous
        active[label] = active.get(label, 0) + delta
        if active[label] == 0:
            del active[label]
        previous = instant
    return durations


def _annotation_de(sortie):
    """Rend l'`Annotation` portee par la sortie du pipeline.

    pyannote 4 n'appelle plus directement une `Annotation` : il enveloppe son
    resultat dans un `DiarizeOutput`, dataclass portant `speaker_diarization`,
    `exclusive_speaker_diarization` et `speaker_embeddings`. La branche 3.x
    rendait l'`Annotation` telle quelle.

    On retient `speaker_diarization`, qui autorise la parole simultanee :
    l'attribution des mots se fait par recouvrement maximal, donc les
    chevauchements sont deja traites en aval, et les ecraser ici perdrait
    l'information sans rien simplifier.
    """
    return getattr(sortie, "speaker_diarization", sortie)


class PyannoteEngine:
    """Separe les locuteurs avec un pipeline pyannote deja charge."""

    def __init__(self, pipeline, model_name: str, device: str = "cpu") -> None:
        self._pipeline = pipeline
        self._name = model_name
        self._device = device
        self._resident_device = device

    @property
    def name(self) -> str:
        return self._name

    def release_gpu(self) -> None:
        """Place le pipeline en RAM jusqu'a la prochaine diarization."""
        if self._resident_device != "cuda":
            return
        import torch

        self._pipeline.to(torch.device("cpu"))
        self._resident_device = "cpu"

    def _ensure_target_device(self) -> None:
        if self._resident_device == self._device:
            return
        import torch

        self._pipeline.to(torch.device(self._device))
        self._resident_device = self._device

    def diarize(
        self,
        audio: np.ndarray,
        num_speakers: int | None,
        min_speakers: int | None,
        max_speakers: int | None,
        hook=None,
    ) -> list[SpeakerSegment]:
        """Rend des segments tries par debut croissant.

        Les etiquettes viennent de pyannote et suivent deja la forme
        `SPEAKER_00`, `SPEAKER_01`, … : aucune renumerotation n'est faite ici.
        """
        import torch

        if audio.size == 0:
            return []

        self._ensure_target_device()
        # pyannote attend un tenseur (canaux, echantillons). `ascontiguousarray`
        # protege d'un tableau non contigu venant d'une tranche de fenetre.
        forme_onde = torch.from_numpy(np.ascontiguousarray(audio)).unsqueeze(0)

        options: dict = {}
        if num_speakers is not None:
            # `num_speakers` fixe le nombre exact ; le combiner aux bornes est
            # contradictoire, et la route rejette deja cette combinaison en 400.
            options["num_speakers"] = num_speakers
        else:
            if min_speakers is not None:
                options["min_speakers"] = min_speakers
            if max_speakers is not None:
                options["max_speakers"] = max_speakers

        sortie = self._pipeline(
            {"waveform": forme_onde, "sample_rate": SAMPLE_RATE},
            hook=hook,
            **options,
        )
        annotation = _annotation_de(sortie)

        segments = [
            SpeakerSegment(
                speaker=str(locuteur),
                start=float(tour.start),
                end=float(tour.end),
            )
            for tour, _, locuteur in annotation.itertracks(yield_label=True)
        ]
        segments.sort(key=lambda segment: (segment.start, segment.end))
        embeddings = {}
        vectors = getattr(sortie, "speaker_embeddings", None)
        if vectors is not None:
            # Pyannote 4 garantit l'ordre annotation.labels(), pas l'ordre
            # chronologique des segments ni celui des suffixes numeriques.
            labels = annotation.labels()
            vectors = np.asarray(vectors)
            if vectors.ndim == 2 and len(vectors) == len(labels):
                durations = _clean_speech_durations(segments)
                for label, vector in zip(labels, vectors):
                    embeddings[str(label)] = SpeakerEmbedding(
                        model=embedding_model_id(self._name),
                        values=tuple(float(value) for value in vector),
                        speech_s=durations.get(str(label), 0.0),
                    )
        return DiarizationSegments(segments, embeddings)


def load_pyannote_engine(
    model_name: str,
    hf_token: str,
    device: str,
    config_path: str | None = None,
) -> PyannoteEngine:
    """Charge le pipeline et le place sur le peripherique demande."""
    import torch
    from pyannote.audio import Pipeline

    logger.info("Chargement du pipeline de diarization %s…", model_name)
    try:
        pipeline = Pipeline.from_pretrained(config_path or model_name, token=hf_token)
    except TypeError:
        # pyannote 3.x attendait `use_auth_token`, renomme en `token` en 4.x.
        pipeline = Pipeline.from_pretrained(config_path or model_name, use_auth_token=hf_token)

    if pipeline is None:
        # `from_pretrained` rend None au lieu de lever quand l'acces est refuse :
        # sans ce garde-fou, la panne n'apparaitrait qu'a la premiere requete,
        # sous la forme d'un AttributeError incomprehensible.
        raise RuntimeError(
            f"pyannote n'a pas pu charger {model_name}. Vérifiez que le compte "
            "HuggingFace a bien accepté les conditions du modèle et que "
            "HF_TOKEN est un token de type read valide."
        )

    pipeline.to(torch.device(device))
    logger.info("Pipeline de diarization chargé sur %s.", device)
    return PyannoteEngine(pipeline=pipeline, model_name=model_name, device=device)
