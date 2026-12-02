"""Execute the notebooks in order with the current environment's Python."""
import argparse
from pathlib import Path
import os
import sys
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO

from jupyter_client.kernelspec import KernelSpec
from nbclient import NotebookClient
from nbformat import read, validate, write
from nbformat.v4 import new_output


def execute_inline(notebook):
    """Execute Python notebooks in-process when the environment blocks kernel sockets."""
    from IPython.core.interactiveshell import InteractiveShell
    from matplotlib_inline.backend_inline import configure_inline_support, set_matplotlib_formats

    import matplotlib
    matplotlib.use('module://matplotlib_inline.backend_inline')
    InteractiveShell.clear_instance()
    shell = InteractiveShell.instance()
    configure_inline_support(shell, 'inline')
    set_matplotlib_formats('png')
    for count, cell in enumerate((c for c in notebook.cells if c.cell_type == 'code'), 1):
        cell.execution_count = count
        cell.outputs = []
        stdout, stderr = StringIO(), StringIO()

        def publish(data, metadata=None, **kwargs):
            cell.outputs.append(new_output('display_data', data=data, metadata=metadata or {}))

        shell.display_pub.publish = publish
        with redirect_stdout(stdout), redirect_stderr(stderr):
            result = shell.run_cell(cell.source, store_history=False)
        error = result.error_before_exec or result.error_in_exec
        if error:
            print(stdout.getvalue(), file=sys.stderr)
            raise error
        for name, stream in [('stdout', stdout), ('stderr', stderr)]:
            if stream.getvalue():
                cell.outputs.insert(0, new_output('stream', name=name, text=stream.getvalue()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', nargs='+', help='Run only the given notebook prefixes, in order.')
    parser.add_argument('--in-place', action='store_true', help='Write outputs into the source notebooks.')
    parser.add_argument('--inline', action='store_true', help='Run in process without kernel sockets.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    destination = root / ('notebooks' if args.in_place else 'outputs/executed')
    destination.mkdir(parents=True, exist_ok=True)
    os.chdir(root)
    paths = sorted((root / 'notebooks').glob('*.ipynb'))
    if args.only:
        paths = [p for p in paths if p.name.split('_')[0] in args.only]
    if not paths:
        parser.error('No matching notebooks.')
    for path in paths:
        print(f'Executing {path.name}', flush=True)
        notebook = read(path, as_version=4)
        validate(notebook)
        if args.inline:
            execute_inline(notebook)
        else:
            client = NotebookClient(notebook, timeout=300, kernel_name='python3')
            manager = client.create_kernel_manager()
            manager._kernel_spec = KernelSpec(
                argv=[sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
                display_name='Python 3',
                language='python',
            )
            client.execute(cwd=str(root))
        write(notebook, destination / path.name)


if __name__ == '__main__':
    main()
