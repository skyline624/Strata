from serveur_ia_engine.server import StateTracker, parse_args, serve

if __name__ == "__main__":
    args = parse_args()
    state = StateTracker()
    state.set_ready()
    serve(args.socket, args.engine_id, "image", "1.0.0", ["mesh", "texturing", "training"], state=state)
