#!/usr/bin/env python3

from typing import Dict, FrozenSet, Set, Tuple

import argparse
import contextlib
import os
import pathlib
import re
import shutil

import attrs


RE_IMPORTS = re.compile(r'% -- begin imports --\n(.*)% -- end imports --\n', flags=re.DOTALL | re.MULTILINE)
RE_SINGLE_IMPORT = re.compile(r'% import (.+) as (\w+)')
RE_EXPORT = re.compile(r'\\label{(.+)} +% export')
RE_REF = re.compile(r'\\ref\{(\w+\.)?([a-zA-Z0-9_:]+)\}', flags=re.MULTILINE)
RE_PDF = re.compile(r'(?<!%).*(\\includegraphics|\\quickfig).*\{([\w-]+\.pdf)\}')
RE_TEX_SUBIMPORTLEVEL = re.compile(r'^\\subimportlevel{(.+)}{(.+)}{(.+)}', flags=re.MULTILINE)
RE_TEX_INPUT = re.compile(r'^\\input{(.+)}', flags=re.MULTILINE)
RE_BIBLIOGRAPHY = re.compile(
        r'^[ \t]*\\(?:bibliography|addbibresource)(?:\[[^\]]*\])?\{([^}]+)\}',
        flags=re.MULTILINE)


@contextlib.contextmanager
def set_directory(path: pathlib.Path):
    origin = pathlib.Path.cwd()
    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(origin)


def path_from_to(source: pathlib.Path, target: pathlib.Path) -> pathlib.Path:
    """Get relative path from source to target"""
    return pathlib.Path(os.path.relpath(target.absolute(), source.absolute()))


def normalize(path: pathlib.Path) -> pathlib.Path:
    """Absolute path with '..' and '.' collapsed lexically.

    Symlinks are deliberately not resolved. A file reached through a symlinked
    directory keeps its position relative to the other sources, which is what
    the relative paths in the TeX sources assume.

    This behavior differs from the OS's interpretation of a path that goes
    through a symlink and then '..', e.g. 'link/../x'. The build directory
    contains only real directories, so the lexical interpretation is the one
    pdflatex sees there.

    Example:
        Suppose the project has the following files:
                /root/lib/macros.tex
                /root/A/Note/main.tex
                /root/Book/ch/source -> /root/B (symlink)

        From /root/A/Note, ".." is collapsed:
                normalize(Path("../..'lib/macros.tex")
                == Path("/root/lib/macros.tex").

        From /root/Book/, the symlink is kept:
                normalize(Path("ch/source/notes.tex"))
                == Path("/root/Book/chi/source/notes.tex")
        whereas Path.resolve() gives /root/B/notes.tex.

        From /root/Book,
                normalize(Path("ch/source/../x.tex"))
                == Path("/root/Book/ch/x.tex")
    """
    return pathlib.Path(os.path.normpath(os.path.abspath(path)))


@attrs.define(frozen=True)
class OutputLayout:
    """Maps source files to their locations in the build directory.

    The build directory mirrors the source tree relative to `root`, the
    deepest directory containing every source file. This keeps all relative
    paths between sources (e.g. '../../TeX/macros.tex') valid in the build
    directory, while guaranteeing that nothing is written outside of it.
    """
    root: pathlib.Path
    build_path: pathlib.Path

    @classmethod
    def from_sources(
            cls,
            sources: Set[pathlib.Path],
            build_path: pathlib.Path,
    ) -> 'OutputLayout':
        """Layout for the given source files (TeX, bibliographies, ...)."""
        directories = [str(normalize(s).parent) for s in sources]
        return cls(
                root=pathlib.Path(os.path.commonpath(directories)),
                build_path=normalize(build_path),
        )

    def destination(self, source: pathlib.Path) -> pathlib.Path:
        """Where a source file goes in the build directory."""
        destination = self.build_path / normalize(source).relative_to(self.root)
        if not destination.is_relative_to(self.build_path):
            raise ValueError(
                    f"Refusing to write {destination}, which is outside the "
                    f"build directory {self.build_path}.")
        return destination


def find_included_tex_files_single_file(
        file: pathlib.Path,
) -> Set[pathlib.Path]:
    """Find all TeX files included in a single file.

    Args:
        file: Path to the file in which we look for other TeX file includes.

    Returns a set of paths to included files.
    """
    with open(file.resolve(), 'r') as readfile:
        text = readfile.read()
    paths: Set[pathlib.Path] = set()

    result = RE_TEX_SUBIMPORTLEVEL.findall(text)
    for directory, filename, _ in result:
        paths.add(file.parent / directory / filename)

    for filepath in RE_TEX_INPUT.findall(text):
        paths.add(file.parent / filepath)

    return paths


def find_included_tex_files_recursively(
        files_to_check: Set[pathlib.Path],
        files_found: Set[pathlib.Path],
) -> Set[pathlib.Path]:
    r"""Recusrively find all TeX files included by a given set of root TeX files.

    This works by recursively following the graph defined by \subimportlevel
    and \input calls, with root notes at each file in files_to_check.

    Args:
        files_to_check: Set of paths where we start looking for TeX includes.
        files_found: Paths we've already identified as in the graph of includes.

    Returns a set of relative paths to included files.
    """
    new_files_found: Set[pathlib.Path] = set()
    if len(files_to_check ) == 0:
        return files_found
    for file in files_to_check:
        files_found.add(file)
        imports = find_included_tex_files_single_file(file)
        for imp in imports:
            new_files_found.add(imp)
    return find_included_tex_files_recursively(
            files_to_check=new_files_found,
            files_found=files_found,
    )


def find_included_tex_files(file: pathlib.Path) -> Set[pathlib.Path]:
    """Find all TeX files included by a given TeX file.

    Args:
        file: Starting point, i.e. main TeX file. We find all other TeX files
            (recursively) included by this file.

    Reeturns a set of relative paths to files included by the main file.
    """
    return find_included_tex_files_recursively(
            files_to_check=set([file]),
            files_found=set(),
    )


class PrefixPool:
    """Generates unique prefixes."""
    def __init__(self):
        self.prefixes: Set[str] = set()

    def get(self) -> str:
        import numpy as np
        # TODO: Remove dependence on numpy
        r = '0'  # Mollify the typechecker
        while 1:
            r = str(int(10**10 * np.random.random()))[0:10]
            if not r in self.prefixes:
                break
        self.prefixes.add(r)
        return r


@attrs.define(frozen=True)
class Export:
    label: str


@attrs.define(frozen=True)
class Module:
    """A single TeX file.

    Attributes
        path: Path to this module's source file.
        exports: All referenceable exports from this module.
        prefix: Prefix prepended to all export labels in this module.
        text: The text of the TeX source file, with all exports rewritten with
            the module's prefix.
        pdfs: Set of paths to pdf files included by this module.

    TODO: extend to other image types, beyond just PDF.
    """
    path: pathlib.Path
    exports: FrozenSet[Export]
    prefix: str
    text: str
    pdfs: FrozenSet[pathlib.Path]


def file_to_module(
        file: pathlib.Path,
        prefix: str,
) -> Module:
    """Get a Module representation of a single TeX file.

    Args:
        file: Path to the TeX file.
        prefix: Prefix to prepend to exported objects.

    Returns a Module representing this file.
    """
    with open(file.resolve(), 'r') as infile:
        text = infile.read()
    exports = frozenset(Export(label=l) for l in RE_EXPORT.findall(text))
    pdfs = frozenset(x for (_, x) in RE_PDF.findall(text))
    
    def replace(matcher) -> str:
        if matcher is None:
            raise ValueError
        return r'\label{' + prefix + matcher.groups()[0] + '} % export'

    new_text = RE_EXPORT.sub(replace, text)
    return Module(
            path=file,
            exports=exports,
            prefix=prefix,
            text=new_text,
            pdfs=pdfs,
    )


def find_imports(text: str) -> Set[Tuple[str, str]]:
    """Get the imports from the text of a TeX file.

    Args:
        text: Text of a TeX file.

    Returns a set of (str, str) each of which represents a module path and our
    alias for that module.
    """
    result_imports = RE_IMPORTS.search(text)
    if result_imports is None:
        return set()
    import_text, = result_imports.groups()
    imports: Set[Tuple[str, str]] = set()
    for line in import_text.split('\n')[:-1]:
        result = RE_SINGLE_IMPORT.match(line)
        if result is None:
            raise ValueError
        module_name, alias = result.groups()
        imports.add((module_name, alias))
    return imports


def find_bibliographies(
        modules: Set[Module],
        main_path: pathlib.Path,
) -> Set[pathlib.Path]:
    r"""Find the bibliography files named by \bibliography or \addbibresource.

    Names are resolved relative to the main file's directory, because that's
    where bibtex runs and because \subimport does not adjust bibliography paths.
    The .bib extension is appended if it's not already there.
    \bibliography may list several comma-separated names.

    Args:
        modules: All modules in the document.
        main_path: Path to the main TeX file.

    Returns a set of paths to the bibliography files that exist. Missing files
    produce a warning; bibtex will report them too.
    """
    bibliographies: Set[pathlib.Path] = set()
    for module in modules:
        for names in RE_BIBLIOGRAPHY.findall(module.text):
            for name in names.split(','):
                name = name.strip()
                if not name:
                    continue
                if not name.endswith('.bib'):
                    name += '.bib'
                path = main_path.parent / name
                if path.is_file():
                    bibliographies.add(path)
                else:
                    print(f"Warning: bibliography {path} named in {module.path} not found")
    return bibliographies


def get_mangled_text(module: Module, modules: Set[Module]) -> str:
    r"""Mangle text in a module.

    Args:
        module: The module whose text we want to mangle.
        modules: The modules available, from which we can import.

    We do the following:
        * Add prefixes to any imported objects, i.e. calles to \ref{...}.

    Returns: Mangled text.
    """
    modules_by_relative_path = {
            path_from_to(module.path.parent, m.path): m
            for m in modules
    }

    imported_modules: Dict[str, Module] = {}  # alias -> module
    # Figure out which modules we're importing
    for alias, pth in {alias: pth for pth, alias in find_imports(module.text)}.items():
        imported_modules[alias] = modules_by_relative_path[pathlib.Path(pth + '.tex')]

    def repl(matcher) -> str:
        module_alias, export_name = matcher.groups()
        if module_alias is None:  # This is an internal reference.
            import_from_module = modules_by_relative_path[module.path.relative_to(module.path.parent)]
            exports_by_name = {e.label: e for e in import_from_module.exports}
            if export_name not in exports_by_name.keys():  # Ref'd item isn't exported
                return f"\\ref{{{export_name}}}"
        else:  # This is an external reference.
            import_from_module = imported_modules[module_alias[:-1]]  # Drop the dot
        exports_by_name = {e.label: e for e in import_from_module.exports}
        return r"\ref{" + import_from_module.prefix + exports_by_name[export_name].label + "}"

    return RE_REF.sub(repl, module.text, count=0)


def build(
        main_path: pathlib.Path,
        build_path: pathlib.Path,
) -> pathlib.Path:
    """Perform all steps needed to build the new TeX files.

    Returns the directory in the build directory containing the processed
    main file, i.e. where pdflatex should be run.
    """
    # 1. Find every TeX file needed to build our document.
    all_paths = find_included_tex_files(main_path)

    # 2. Build a Module for each TeX file.
    prefix_pool = PrefixPool()
    modules = {file_to_module(p, prefix_pool.get()) for p in all_paths}

    # The bibliographies may live outside the TeX sources' directories, so
    # they must be included in the file layout.
    bibliographies = find_bibliographies(modules, main_path)

    layout = OutputLayout.from_sources(all_paths | bibliographies, build_path)

    # 3. Get mangled text for each Module.
    all_texts = {
            module.path: get_mangled_text(module, modules)
            for module in modules
    }

    # 4. Write out all mangled text to a build directory.
    for path, text in all_texts.items():
        outpath = layout.destination(path)
        print(f"Writing to {outpath}")
        outpath.parent.mkdir(exist_ok=True, parents=True)
        outpath.write_text(text)

    # 5. Copy image files to the build directory.
    for module in modules:
        for path_pdf_relative_to_module in module.pdfs:
            path_pdf = module.path.parent / path_pdf_relative_to_module
            new_path = layout.destination(path_pdf)
            new_path.parent.mkdir(exist_ok=True, parents=True)
            shutil.copy(path_pdf, new_path)

    # 6. Copy bibliographies to the build directory.
    for source in bibliographies:
        destination = layout.destination(source)
        destination.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy(source, destination)

    return layout.destination(main_path).parent


def main():
    parser = argparse.ArgumentParser(description="Build a TeX document")
    args = parser.parse_args()
    build_path = normalize(pathlib.Path('texbuild-out'))
    main_build_dir = build(
            pathlib.Path('main.tex'),
            build_path,
    )
    with set_directory(main_build_dir):
        os.system("pdflatex main.tex")
        os.system("pdflatex main.tex")
        os.system("bibtex main.aux")
        os.system("pdflatex main.tex")
        os.system("pdflatex main.tex")

    # The main file may be nested in the build directory (if it includes
    # files from parent directories), but the result always goes here.
    pdf = main_build_dir / 'main.pdf'
    if main_build_dir != build_path and pdf.exists():
        shutil.copy(pdf, build_path / 'main.pdf')


if __name__ == "__main__":
    main()
