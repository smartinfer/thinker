"""Network discovery is an explicit CLI/initialization operation, never inference."""
import json
import os
from pathlib import Path

from .model_catalog import (DEFAULT_PATH, atomic_write, discover, ensure_model,
                            inspect_model, read_snapshot, refresh_registered)
from .model_metadata import MetadataError, explicit_metadata


def add_commands(sub):
    model = sub.add_parser("model", help="Register and inspect provider model metadata")
    actions = model.add_subparsers(dest="model_action", required=True)
    for action in ("discover", "register", "ensure", "inspect"):
        command = actions.add_parser(action)
        command.add_argument("--provider", required=True)
        if action != "discover":
            command.add_argument("--model", required=True)
            command.add_argument("--catalog", type=Path, default=DEFAULT_PATH)
        if action in ("register", "ensure"):
            command.add_argument("--offline", action="store_true")
            command.add_argument("--context-window-tokens", type=int)
            command.add_argument("--max-output-tokens", type=int)
    catalog = sub.add_parser("catalog", help="Refresh or export immutable model snapshots")
    actions = catalog.add_subparsers(dest="catalog_action", required=True)
    for action in ("refresh", "export", "inspect"):
        command = actions.add_parser(action)
        command.add_argument("--catalog", type=Path, default=DEFAULT_PATH)
        if action == "refresh":
            command.add_argument("--registered", action="store_true", required=True)
        if action == "export":
            command.add_argument("--output", type=Path, required=True)


def handle(args):
    credentials = {"openai": os.environ.get("OPENAI_API_KEY"), "anthropic": os.environ.get("ANTHROPIC_API_KEY")}
    try:
        if args.cmd == "model":
            if args.model_action == "discover":
                result = {"provider": args.provider, "models": discover(args.provider, credentials.get(args.provider))}
            elif args.model_action == "inspect":
                result = inspect_model(args.catalog, args.provider, args.model)
            else:
                context, output = args.context_window_tokens, args.max_output_tokens
                if (context is None) != (output is None):
                    raise MetadataError("Explicit context and maximum output limits must be supplied together")
                if args.offline and context is not None:
                    raise MetadataError("Offline lookup cannot register an override")
                explicit = explicit_metadata(args.provider, args.model, context, output) if context is not None else None
                ensure_model(args.provider, args.model, catalog_path=args.catalog,
                             api_key=credentials.get(args.provider), explicit=explicit,
                             mode="offline" if args.offline else "refresh" if args.model_action == "register" else "auto")
                result = inspect_model(args.catalog, args.provider, args.model)
        elif args.catalog_action == "refresh":
            result = {"catalog_revision": refresh_registered(args.catalog, credentials=credentials)}
        else:
            snapshot, revision = read_snapshot(args.catalog)
            if args.catalog_action == "export":
                # Export exactly the bytes that were validated, not a later concurrent refresh.
                raw = (json.dumps(snapshot, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode()
                atomic_write(args.output, raw)
                import hashlib
                revision = hashlib.sha256(raw).hexdigest()
            result = {"catalog_revision": revision, "models": sorted(snapshot["models"])}
        print(json.dumps(result, indent=2))
    except (MetadataError, OSError) as exc:
        raise SystemExit(str(exc)) from None
