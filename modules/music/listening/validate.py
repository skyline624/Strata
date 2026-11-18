"""Validation d'une proposition de la console. Un document UTF-8 par appel."""
import json
import sys

from sequences.redaction.suno import comparer, valider


if __name__ == "__main__":
    proposition = json.load(sys.stdin)
    operation = comparer if sys.argv[1:] == ["compare"] else valider
    json.dump(operation(**proposition), sys.stdout)
