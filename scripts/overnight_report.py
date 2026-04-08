from flex_arc.cli.app import app
import sys

if __name__ == "__main__":
    sys.argv[1:1] = ["analysis", "overnight-report"]
    app()
