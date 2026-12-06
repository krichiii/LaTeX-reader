r"""Rewrite LaTeX labels into one canonical spelling.

The dataset often writes the same rendered formula in different ways: ``\to`` and
``\rightarrow``, ``\frac 1 2`` and ``\frac { 1 } { 2 }``, ``{ \frac { a } { b } }``
with or without the outer braces. An image cannot show which spelling was used, so
the model was being trained to guess, and exact match counted those guesses as errors.

`normalize` maps every such variant to one form:

- synonyms become the dataset's more frequent spelling (``\to`` -> ``\rightarrow``);
- ``\mathcal { X }`` and ``\mathbf { X }`` become ``{ \cal X }`` and ``{ \bf X }``;
- arguments of known commands and of ``^`` / ``_`` are always braced;
- ``{ { X } }`` becomes ``{ X }``;
- braces around a single ordinary atom that is not an argument are removed
  (``= { \frac { a } { b } }`` -> ``= \frac { a } { b }``, ``{ x }`` -> ``x``).

Brace rewriting needs to know which groups are arguments, so it is skipped for
formulas with unbalanced braces or with layout commands whose arguments are not
plain groups (``\put``, ``\kern``, ...). Those only get the synonym mapping.
The function is idempotent: normalizing twice gives the same tokens.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Both spellings render the same; the value is the more frequent one in the training split.
SYNONYMS = {
    "\\to": "\\rightarrow",
    "\\ast": "*",
    "\\dots": "\\ldots",
    "\\dag": "\\dagger",
    "\\ddag": "\\ddagger",
    "\\ge": "\\geq",
    "\\le": "\\leq",
    "\\ne": "\\neq",
    "\\vert": "|",
    "\\Vert": "\\|",
    "\\lbrace": "\\{",
    "\\rbrace": "\\}",
    "\\land": "\\wedge",
    "\\left\\vert": "\\left|",
    "\\right\\vert": "\\right|",
    "\\left\\lbrace": "\\left\\{",
    "\\right\\rbrace": "\\right\\}",
    "\\left\\lbrack": "\\left[",
    "\\right\\rbrack": "\\right]",
}

# Commands with an argument that are rewritten as the equivalent font switch.
FONT_SWITCHES = {"\\mathcal": "\\cal", "\\mathbf": "\\bf"}

ACCENTS = {
    "\\acute", "\\bar", "\\breve", "\\check", "\\ddot", "\\dot", "\\grave", "\\hat",
    "\\tilde", "\\vec", "\\widehat", "\\widetilde",
}
# Commands that expand to a plain group, so a script after them attaches the same way
# whether or not the application is wrapped in braces.
GROUP_LIKE = {
    "\\mathrm", "\\mathit", "\\mathsf", "\\textbf", "\\textit", "\\textnormal",
    "\\textrm", "\\textsf", "\\texttt", "\\textup", "\\frac", "\\binom",
}
ARITY = {
    **{name: 1 for name in ACCENTS},
    **{name: 1 for name in GROUP_LIKE},
    **{name: 1 for name in FONT_SWITCHES},
    "\\frac": 2, "\\binom": 2, "\\stackrel": 2,
    "\\sqrt": 1, "\\overline": 1, "\\underline": 1, "\\overbrace": 1, "\\underbrace": 1,
    "\\overleftarrow": 1, "\\overrightarrow": 1, "\\mathbin": 1, "\\mathop": 1,
    "\\mathrel": 1, "\\fbox": 1, "\\phantom": 1, "\\hphantom": 1, "\\vphantom": 1,
    "\\smash": 1, "\\llap": 1, "\\rlap": 1, "\\lefteqn": 1, "\\pmod": 1, "\\ensuremath": 1,
}
# A braced group of a single one of these can lose its braces when it is not an argument.
# Binary operators, relations and big operators are left out: braces change their spacing
# or limit placement.
UNWRAPPABLE_COMMANDS = ACCENTS | GROUP_LIKE | {
    "\\sqrt", "\\overline", "\\underline", "\\overleftarrow", "\\overrightarrow",
    "\\phantom", "\\hphantom", "\\vphantom",
}
# Delimiter prefixes: the next token is their delimiter, never a free group.
TAKES_NEXT_TOKEN = {
    "\\left", "\\right", "\\not", "\\big", "\\bigl", "\\bigr", "\\bigm", "\\Big", "\\Bigl",
    "\\Bigr", "\\Bigm", "\\bigg", "\\biggl", "\\biggr", "\\Bigg", "\\Biggl", "\\Biggr", "\\Biggm",
}
# Environments whose first group is a column spec, kept exactly as written.
TAKES_SPEC = {"\\begin{array}", "\\begin{tabular}", "\\begin{picture}"}
# Commands whose arguments are not plain groups (dimensions, coordinates, ...). A formula
# that uses one is left with only the synonym mapping.
OPAQUE = {
    "\\kern", "\\mkern", "\\mskip", "\\vskip", "\\raise", "\\lower", "\\raisebox", "\\put",
    "\\multiput", "\\makebox", "\\framebox", "\\parbox", "\\setlength", "\\setcounter",
    "\\renewcommand", "\\special", "\\line", "\\circle", "\\skew", "\\buildrel", "\\label",
    "\\ref", "\\cite", "\\mathversion", "\\fboxsep", "\\unitlength", "\\arraystretch",
    "\\protect", "\\protectu", "\\noalign", "\\ooalign", "\\crcr", "\\begin{picture}",
    "\\hspace", "\\vspace",  # also take a starred form: \hspace * { ... }
}
GREEK = {
    "\\alpha", "\\beta", "\\gamma", "\\delta", "\\epsilon", "\\varepsilon", "\\zeta", "\\eta",
    "\\theta", "\\vartheta", "\\iota", "\\kappa", "\\lambda", "\\mu", "\\nu", "\\xi", "\\pi",
    "\\varpi", "\\rho", "\\varrho", "\\sigma", "\\varsigma", "\\tau", "\\upsilon", "\\phi",
    "\\varphi", "\\chi", "\\psi", "\\omega", "\\Gamma", "\\Delta", "\\Theta", "\\Lambda", "\\Xi",
    "\\Pi", "\\Sigma", "\\Upsilon", "\\Phi", "\\Psi", "\\Omega",
}
ORDINARY_WORDS = GREEK | {
    "\\partial", "\\infty", "\\nabla", "\\hbar", "\\ell", "\\imath", "\\jmath", "\\aleph",
    "\\wp", "\\Re", "\\Im", "\\emptyset",
}
SCRIPTS = {"^", "_", "\\sp", "\\sb"}
_CONTROL_WORD = re.compile(r"\\[A-Za-z]+")


@dataclass
class Group:
    children: list = field(default_factory=list)


def normalize(tokens: list[str]) -> list[str]:
    tokens = [SYNONYMS.get(token, token) for token in tokens]
    if OPAQUE.intersection(tokens):
        return tokens
    tree = _parse(tokens)
    if tree is None:
        return tokens
    try:
        return _flatten(_Normalizer(tree).run())
    except _Unsupported:
        return tokens


def normalize_text(text: str) -> str:
    return " ".join(normalize(text.split()))


class _Unsupported(Exception):
    """The formula has a shape the brace rules do not handle safely."""


def _parse(tokens: list[str]) -> list | None:
    """Nest tokens into Groups at braces; None if the braces are unbalanced."""
    stack: list[list] = [[]]
    for token in tokens:
        if token == "{":
            stack.append([])
        elif token == "}":
            if len(stack) == 1:
                return None
            children = stack.pop()
            stack[-1].append(Group(children))
        else:
            stack[-1].append(token)
    return stack[0] if len(stack) == 1 else None


def _flatten(nodes: list) -> list[str]:
    tokens: list[str] = []
    for node in nodes:
        if isinstance(node, Group):
            tokens.append("{")
            tokens.extend(_flatten(node.children))
            tokens.append("}")
        else:
            tokens.append(node)
    return tokens


def _collapse(group: Group) -> Group:
    """{ { X } } -> { X }, at any depth."""
    while len(group.children) == 1 and isinstance(group.children[0], Group):
        group = group.children[0]
    return group


def _is_simple_token(token: str) -> bool:
    """A token that can stand alone as an argument, such as `2`, `x` or `\\alpha`."""
    if token in SCRIPTS or token in ("&", "\\\\", "[", "]"):
        return False
    if token in ARITY or token in TAKES_NEXT_TOKEN or token in TAKES_SPEC:
        return False
    return len(token) == 1 or token.startswith("\\")


class _Normalizer:
    def __init__(self, nodes: list):
        self.root = nodes

    def run(self) -> list:
        return self.sequence(self.root)

    def sequence(self, nodes: list) -> list:
        out: list = []
        index = 0
        while index < len(nodes):
            node = nodes[index]
            if isinstance(node, Group):
                following = nodes[index + 1] if index + 1 < len(nodes) else None
                out.extend(self.free_group(node, following))
                index += 1
            elif node in SCRIPTS:
                argument, index = self.argument(nodes, index + 1)
                out += [node, argument]
            elif node in ARITY:
                application, index = self.application(nodes, index)
                out.extend(application)
            elif node in TAKES_NEXT_TOKEN or node in TAKES_SPEC:
                out.append(node)
                if index + 1 < len(nodes):
                    out.append(nodes[index + 1])  # kept exactly as written
                index += 2
            else:
                out.append(node)
                index += 1
        return out

    def application(self, nodes: list, index: int) -> tuple[list, int]:
        """A command with all its arguments braced; returns the nodes and the next index."""
        command = nodes[index]
        index += 1
        out: list = []
        if command == "\\sqrt" and index < len(nodes) and nodes[index] == "[":
            end = self.closing_bracket(nodes, index)
            out += ["[", *self.sequence(nodes[index + 1:end]), "]"]
            index = end + 1
        arguments = []
        for _ in range(ARITY[command]):
            argument, index = self.argument(nodes, index)
            arguments.append(argument)
        if command in FONT_SWITCHES:
            return [Group([FONT_SWITCHES[command], *arguments[0].children])], index
        return [command, *out, *arguments], index

    def argument(self, nodes: list, index: int) -> tuple[Group, int]:
        if index >= len(nodes):
            raise _Unsupported
        node = nodes[index]
        if isinstance(node, Group):
            return _collapse(Group(self.sequence(node.children))), index + 1
        if node in ARITY:
            application, index = self.application(nodes, index)
            return _collapse(Group(application)), index
        if _is_simple_token(node):
            return Group([node]), index + 1
        raise _Unsupported

    @staticmethod
    def closing_bracket(nodes: list, start: int) -> int:
        depth = 0
        for position in range(start, len(nodes)):
            if nodes[position] == "[":
                depth += 1
            elif nodes[position] == "]":
                depth -= 1
                if depth == 0:
                    return position
        raise _Unsupported

    def free_group(self, group: Group, following) -> list:
        """A group that is not an argument: drop its braces if they change nothing."""
        children = self.sequence(group.children)
        before_script = isinstance(following, str) and (following in SCRIPTS or following == "'")
        if len(children) == 1 and isinstance(children[0], Group):
            return children  # { { X } } -> { X }
        if len(children) == 1 and self.ordinary_token(children[0]):
            return children
        first = children[0] if children else None
        if isinstance(first, str) and first in UNWRAPPABLE_COMMANDS and self.single_application(children):
            # An accent keeps its braces before a script: TeX places the script differently.
            if not before_script or first in GROUP_LIKE:
                return children
        return [Group(children)]

    @staticmethod
    def ordinary_token(node) -> bool:
        if isinstance(node, Group):
            return False
        return (len(node) == 1 and node.isalnum()) or node in ORDINARY_WORDS

    @staticmethod
    def single_application(children: list) -> bool:
        """Whether `children` is exactly one command followed by its (braced) arguments."""
        command = children[0]
        position = 1
        if command == "\\sqrt" and len(children) > 1 and children[1] == "[":
            depth = 0
            for position in range(1, len(children)):
                if children[position] == "[":
                    depth += 1
                elif children[position] == "]":
                    depth -= 1
                    if depth == 0:
                        break
            position += 1
        rest = children[position:]
        return len(rest) == ARITY[command] and all(isinstance(node, Group) for node in rest)
