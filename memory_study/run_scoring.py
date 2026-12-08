"""Command-line entry point: ``python run_scoring.py --data ... --out ...`` (see README.md).

Inside a Colab kernel (``colab exec``), call ``memstudy.runner.main([...])`` instead, because a
kernel's ``sys.argv`` belongs to the kernel.
"""

from memstudy.runner import main

if __name__ == "__main__":
    main()
