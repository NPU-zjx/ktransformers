import os

if os.environ.get("KTRL_PUBLICATION_OUTPUT"):
    try:
        from ktrl.weights.receiver.serving import install
        install()
    except Exception:
        import traceback
        traceback.print_exc()
        os._exit(79)
