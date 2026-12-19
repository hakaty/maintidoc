"""Local command line for generation, ingestion, search and backup of M10."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

from pydantic import ValidationError

from app.config import get_settings
from app.corpus.backup import export_corpus, restore_corpus
from app.corpus.index import CorpusIndex, SearchScope
from app.corpus.ingest import ingest
from app.corpus.manifest import discover, load_manifest
from app.corpus.search import answer_corpus, search_image, search_text
from app.ingestion.ocr import OCRSettings


def _scope_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--equipment-type")
    parser.add_argument("--document-id")
    parser.add_argument("--version")
    parser.add_argument("--group", action="append")


def _make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Corpus multidocument local MaintiDoc.")
    parser.add_argument("--schema", default=os.getenv("CORPUS_SCHEMA", "maintidoc_corpus"))
    parser.add_argument("--root", type=Path, default=os.getenv("CORPUS_ROOT"))
    commands = parser.add_subparsers(dest="command", required=True)

    load = commands.add_parser("ingest", help="Ingestion ou reprise des PDF.")
    incoming = load.add_mutually_exclusive_group(required=True)
    incoming.add_argument("--manifest", type=Path)
    incoming.add_argument("--source", type=Path)
    _scope_flags(load)
    load.add_argument("--equipment-id")
    load.add_argument("--document-type")
    load.add_argument("--provenance")
    load.add_argument("--synthetic", action="store_true")
    load.add_argument("--replace", action="store_true")
    load.add_argument("--document-batch", type=int, default=12)
    load.add_argument("--clip-batch", type=int, default=4)
    load.add_argument(
        "--tessdata", default=os.getenv("CORPUS_TESSDATA") or os.getenv("TESSDATA_PREFIX")
    )
    load.add_argument("--ocr-dpi", type=int, choices=range(72, 241), default=165, metavar="72..240")

    search = commands.add_parser("search", help="Recherche documentaire ou visuelle.")
    _scope_flags(search)
    query = search.add_mutually_exclusive_group(required=True)
    query.add_argument("--query")
    query.add_argument("--image", type=Path)
    search.add_argument("--figures", action="store_true")
    search.add_argument("--mode", choices=["hybrid", "vector"], default="hybrid")
    search.add_argument("--k", type=int, choices=range(1, 11), default=5, metavar="1..10")

    answer = commands.add_parser("answer", help="Réponse avec citations multidocuments.")
    answer.add_argument("question")
    answer.add_argument("--image", type=Path)
    _scope_flags(answer)

    commands.add_parser("list", help="Liste des versions publiées.")
    commands.add_parser("export", help="Exporter le corpus isolé.").add_argument(
        "archive", type=Path
    )
    commands.add_parser("restore", help="Restaurer dans un corpus isolé.").add_argument(
        "archive", type=Path
    )
    return parser


def _source(args):
    if args.manifest:
        return args.manifest.parent, load_manifest(args.manifest)
    if not all(
        (args.version, args.equipment_type, args.document_type, args.group, args.provenance)
    ):
        raise ValueError("Avec --source, indiquer version, famille, type, groupe et provenance.")
    return discover(
        args.source,
        version=args.version,
        equipment_type=args.equipment_type,
        equipment_id=args.equipment_id,
        document_type=args.document_type,
        access_groups=args.group,
        provenance=args.provenance,
        synthetic=args.synthetic,
        document_id=args.document_id,
    )


def _dispatch(args, index: CorpusIndex) -> tuple[dict, int]:
    if args.command == "ingest":
        root, manifest = _source(args)
        result = ingest(
            index,
            root,
            manifest,
            ocr=OCRSettings(tessdata=args.tessdata, dpi=args.ocr_dpi),
            document_batch=args.document_batch,
            clip_batch=args.clip_batch,
            replace=args.replace,
        )
        return result.to_dict(), int(bool(result.errors or result.duplicates))
    if args.command == "list":
        return {"documents": index.records()}, 0
    if args.command == "export":
        return {"exported": export_corpus(index, args.archive)}, 0
    if args.command == "restore":
        return {"restored": restore_corpus(index, args.archive)}, 0
    scope = SearchScope(
        equipment_type=args.equipment_type,
        document_id=args.document_id,
        document_version=args.version,
        access_groups=tuple(args.group) if args.group else None,
    )
    if args.command == "answer":
        answer = answer_corpus(index, args.question, scope, image=args.image)
        return answer.model_dump(), int(bool(answer.error))
    if args.image:
        nodes = search_image(index, args.image, scope, k=args.k)
    else:
        nodes = search_text(
            index,
            args.query,
            scope,
            k=args.k,
            mode=args.mode,
            content_type="image_description" if args.figures else None,
        )
    return {"results": [asdict(node) for node in nodes]}, 0


def main() -> int:
    args = _make_parser().parse_args()
    try:
        index = CorpusIndex(
            get_settings(), args.schema, args.root or Path("data/corpus/runtime") / args.schema
        )
        output, code = _dispatch(args, index)
    except ValidationError as exc:
        output, code = (
            {
                "error": "Métadonnées invalides",
                "fields": [".".join(map(str, error["loc"])) for error in exc.errors()],
            },
            1,
        )
    except Exception as exc:
        message = str(exc) if type(exc) is ValueError else type(exc).__name__
        output, code = {"error": message}, 1
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
