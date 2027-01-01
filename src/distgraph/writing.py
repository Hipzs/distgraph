"""Écriture LaTeX des formules : un nombre à virgule plutôt qu'une fraction illisible.

Les calculs gardent des fractions exactes : 1,4142² y vaut 49999041/25000000. On lit 1,99996 ;
1/3 ou 3/2 restent des fractions.
"""
from __future__ import annotations

import sympy as sp
from sympy.printing.latex import LatexPrinter

DIGITS = 6          # chiffres gardés


def ugly(r, exact=False):
    """Fraction à écrire en nombre à virgule. `exact` : seulement celles qui viennent d'un nombre à virgule, et les énormes."""
    if not r.is_Rational or r.q == 1:
        return False
    rest = r.q
    for f in (2, 5):
        while rest % f == 0:
            rest //= f
    typed = rest == 1 and r.q % 5 == 0          # 67/50 = 1,34
    if typed and (r.q >= 20 and abs(r.p) >= 10 or r.q > 100):
        return True
    return max(abs(r.p), r.q) >= 10 ** 5 if exact else r.q > 100 or abs(r.p) >= 1000


def decimal(r):
    """49999041/25000000 -> « 1{,}99996 »."""
    text = f"{float(r):.{DIGITS}g}"
    if "e" not in text:
        return text.replace(".", "{,}")
    digits, power = text.split("e")
    power = f"10^{{{int(power)}}}"
    return {"1": power, "-1": "-" + power}.get(digits, digits.replace(".", "{,}") + r" \cdot " + power)


class _Printer(LatexPrinter):
    exact = False

    def _as_ordered_terms(self, e, order=None):
        """« x − v » plutôt que « − v + x » : une somme commence par un terme positif."""
        terms = super()._as_ordered_terms(e, order)
        if terms and terms[0].could_extract_minus_sign():
            first = next((t for t in terms if not t.could_extract_minus_sign()), None)
            if first is not None:
                terms = [first, *(t for t in terms if t is not first)]
        return terms

    def _print_Rational(self, r):
        return decimal(r) if ugly(r, self.exact) else super()._print_Rational(r)

    def _print_Mul(self, e):
        c, rest = e.as_coeff_Mul()
        if not ugly(c, self.exact):
            return super()._print_Mul(e)
        top, bottom = sp.fraction(rest)
        bottom, c = self._reduced(bottom, c)
        sums = [f for f in sp.Mul.make_args(top) if f.is_Add]
        if sums:            # le nombre entre dans la première parenthèse : 0,0001 (5000 k − 41) donne 0,5 k − 0,0041
            inside = self._print(sp.Add(*(c * t for t in sums[0].args)))
            others = top / sums[0]
            text = inside if others == 1 else self._joined(self._print(others), rf"\left({inside}\right)")
        elif float(f"{float(c):.{DIGITS}g}") in (1, -1) and top != 1:
            text = ("-" if c < 0 else "") + self._print(top)
        else:
            text = decimal(c) if top == 1 else self._joined(decimal(c), self._print(top))
        if bottom == 1:
            return text
        minus = text.startswith("-") and not sums
        return ("- " if minus else "") + rf"\frac{{{text[1:] if minus else text}}}{{{self._print(bottom)}}}"

    @staticmethod
    def _joined(a, b):
        return f"{a} \\cdot {b}" if b[0].isdigit() else f"{a} {b}"

    @staticmethod
    def _reduced(bottom, c):
        """Une somme au dénominateur avec de grands entiers : on la divise par le plus grand."""
        for f in sp.Mul.make_args(bottom):
            if f.is_Add:
                size = max(abs(t.as_coeff_Mul()[0]) for t in f.args)
                if size.is_Rational and size >= 1000:
                    bottom, c = bottom / f * sp.Add(*(t / size for t in f.args)), c / size
        return bottom, c


def latex(e, names, exact=False):
    printer = _Printer({"ln_notation": True, "symbol_names": names})
    printer.exact = exact
    return printer.doprint(e)
