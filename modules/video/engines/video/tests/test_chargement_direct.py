from serveur_ia_diffsynth.native import chargement_direct


def test_a_file_in_the_page_cache_is_read_through_it(tmp_path):
    path = tmp_path / "weights.safetensors"
    path.write_bytes(b"\x01" * (4 * 2**20))
    path.read_bytes()

    assert chargement_direct.part_en_cache(str(path)) > 0.9
    assert chargement_direct._en_reserve(str(path))


def test_an_unknown_residency_keeps_the_direct_read(tmp_path):
    missing, empty = tmp_path / "missing.safetensors", tmp_path / "empty.safetensors"
    empty.write_bytes(b"")

    assert chargement_direct.part_en_cache(str(missing)) == 0.0
    assert chargement_direct.part_en_cache(str(empty)) == 0.0
    assert not chargement_direct._en_reserve(str(missing))
