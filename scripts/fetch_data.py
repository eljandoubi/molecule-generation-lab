"""Download ZINC250k from the chemical_vae repository into data/."""

from pathlib import Path

from molecule_generation.download import fetch

URL = (
    "https://raw.githubusercontent.com/aspuru-guzik-group/chemical_vae/master/"
    "models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv"
)
SHA256 = "35e3f1a52b1badc0697e373d73a18ad773f415936ff992f4c6baa2e067b3e6ae"
DEST = Path(__file__).resolve().parents[1] / "data" / "zinc250k.csv"


def main() -> None:
    print(fetch(URL, DEST, SHA256))


if __name__ == "__main__":
    main()
