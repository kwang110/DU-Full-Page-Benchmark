from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from bs4 import BeautifulSoup, NavigableString, Tag


# ----------------------------
# Tree node for HTML table DOM
# ----------------------------
@dataclass
class TEDSNode:
    tag: str
    text: str = ""
    colspan: int = 1
    rowspan: int = 1
    children: List["TEDSNode"] = field(default_factory=list)

    def size(self) -> int:
        return 1 + sum(child.size() for child in self.children)


# ----------------------------
# Basic Levenshtein distance
# ----------------------------
def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    if len(a) < len(b):
        a, b = b, a

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            insert_cost = curr[j - 1] + 1
            delete_cost = prev[j] + 1
            replace_cost = prev[j - 1] + (ca != cb)
            curr.append(min(insert_cost, delete_cost, replace_cost))
        prev = curr
    return prev[-1]


def normalized_text_distance(a: str, b: str) -> float:
    a = " ".join(a.split())
    b = " ".join(b.split())
    if not a and not b:
        return 0.0
    return levenshtein(a, b) / max(len(a), len(b), 1)


# ----------------------------
# HTML -> TEDS tree
# ----------------------------
def extract_first_table(html: str) -> Optional[Tag]:
    soup = BeautifulSoup(html, "html.parser")
    return soup.find("table")


def build_teds_tree(elem) -> Optional[TEDSNode]:
    if elem is None:
        return None

    if isinstance(elem, NavigableString):
        txt = " ".join(str(elem).split())
        if txt == "":
            return None
        return TEDSNode(tag="text", text=txt)

    if not isinstance(elem, Tag):
        return None

    tag = elem.name.lower()

    # only keep table-relevant DOM plus text
    allowed = {"table", "thead", "tbody", "tfoot", "tr", "td", "th"}
    if tag not in allowed:
        children = []
        for child in elem.children:
            node = build_teds_tree(child)
            if node is not None:
                children.append(node)

        if len(children) == 1:
            return children[0]
        if len(children) > 1:
            return TEDSNode(tag="group", children=children)
        return None

    colspan = int(elem.attrs.get("colspan", 1)) if tag in {"td", "th"} else 1
    rowspan = int(elem.attrs.get("rowspan", 1)) if tag in {"td", "th"} else 1

    node = TEDSNode(tag=tag, colspan=colspan, rowspan=rowspan)

    for child in elem.children:
        child_node = build_teds_tree(child)
        if child_node is not None:
            node.children.append(child_node)

    return node


# ----------------------------
# Node substitution cost
# ----------------------------
def rename_cost(a: TEDSNode, b: TEDSNode) -> float:
    if a.tag != b.tag:
        return 1.0

    if a.tag in {"td", "th"}:
        attr_penalty = 0.0
        if a.colspan != b.colspan:
            attr_penalty += 0.5
        if a.rowspan != b.rowspan:
            attr_penalty += 0.5
        return min(1.0, attr_penalty)

    if a.tag == "text":
        return normalized_text_distance(a.text, b.text)

    return 0.0


# ----------------------------
# Ordered tree edit distance
# Simplified recursive DP
# ----------------------------
def subtree_delete_cost(node: TEDSNode) -> float:
    return float(node.size())


def subtree_insert_cost(node: TEDSNode) -> float:
    return float(node.size())


def tree_edit_distance(a: Optional[TEDSNode], b: Optional[TEDSNode]) -> float:
    if a is None and b is None:
        return 0.0
    if a is None:
        return subtree_insert_cost(b)
    if b is None:
        return subtree_delete_cost(a)

    root_cost = rename_cost(a, b)

    m, n = len(a.children), len(b.children)
    dp = [[0.0] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        dp[i][0] = dp[i - 1][0] + subtree_delete_cost(a.children[i - 1])

    for j in range(1, n + 1):
        dp[0][j] = dp[0][j - 1] + subtree_insert_cost(b.children[j - 1])

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            delete_op = dp[i - 1][j] + subtree_delete_cost(a.children[i - 1])
            insert_op = dp[i][j - 1] + subtree_insert_cost(b.children[j - 1])
            match_op = dp[i - 1][j - 1] + tree_edit_distance(a.children[i - 1], b.children[j - 1])
            dp[i][j] = min(delete_op, insert_op, match_op)

    return root_cost + dp[m][n]


# ----------------------------
# Public TEDS function
# ----------------------------
def table_teds(pred_html: str, gt_html: str) -> float:
    """
    Compute TEDS similarity between two HTML tables.

    Args:
        pred_html: predicted HTML string
        gt_html: ground-truth HTML string

    Returns:
        similarity score in [0, 1]
    """
    pred_table = extract_first_table(pred_html)
    gt_table = extract_first_table(gt_html)

    if pred_table is None and gt_table is None:
        return 1.0
    if pred_table is None or gt_table is None:
        return 0.0

    pred_tree = build_teds_tree(pred_table)
    gt_tree = build_teds_tree(gt_table)

    if pred_tree is None and gt_tree is None:
        return 1.0
    if pred_tree is None or gt_tree is None:
        return 0.0

    dist = tree_edit_distance(pred_tree, gt_tree)
    norm = max(pred_tree.size(), gt_tree.size(), 1)
    score = 1.0 - (dist / norm)
    return max(0.0, min(1.0, score))


# ----------------------------
# Example

#It supports table, thead, tbody, tfoot, tr, td, th
#It includes rowspan and colspan penalties
#Text differences inside cells are handled with normalized Levenshtein distance
#Extra or missing rows/cells reduce the score naturally
# ----------------------------
if __name__ == "__main__":
    gt = """
    <table>
      <tr><th>Name</th><th>Age</th></tr>
      <tr><td>Alice</td><td>20</td></tr>
    </table>
    """

    pred = """
    <table>
      <tr><th>Name</th><th>Age</th></tr>
      <tr><td>Alic</td><td>20</td></tr>
    </table>
    """

    print("TEDS:", table_teds(pred, gt))
