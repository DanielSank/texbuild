from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from texbuild.build import PrefixPool, file_to_module, get_mangled_text


class BuildTest(TestCase):
    def test_prefix_pool_retries_collisions(self):
        pool = PrefixPool()
        with patch('random.randrange', side_effect=[42, 42, 17]):
            self.assertEqual(pool.get(), '42')
            self.assertEqual(pool.get(), '17')

    def test_local_and_imported_references(self):
        sources = Path(__file__).resolve().parents[1] / 'src' / 'texbuild' / 'test'
        foo = file_to_module(sources / 'foo.tex', '42')
        bar = file_to_module(sources / 'bar.tex', '17')
        modules = {foo, bar}

        local = get_mangled_text(foo, modules)
        self.assertIn(r'\label{42stokes}', local)
        self.assertIn(r'\ref{42stokes}', local)
        self.assertIn(r'\ref{euler}', local)
        self.assertIn(r'\ref{42stokes}', get_mangled_text(bar, modules))
