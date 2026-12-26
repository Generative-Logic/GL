# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Every batch setting the run configurator shows, with its meaning, the main run's values and examples.

A batch config carries two parameter objects: `parameters`, read by the
conjecturer (`Conjecturer::loadConfiguration`), and `prover_parameters`, read
by the prover (`ProverInitialization::initialize`) and by the run-mode sniff
(`skip_compression`). A key absent from a config takes the loader default
recorded here, so the GUI stores only the values a batch sets explicitly and
the compiler writes only those.

Fields that no code reads are left out on purpose: `apply_in_premise_filter`,
`max_complexity_if_anchor_parameter_connected` (without a suffix), and the
retired split knobs `maxNumberHashRequests`, `fixed_number_splits`,
`second_split_submatch_cap`, `split_growth_factor`, `max_number_splits`,
`split_fallback_ratio`. Three prover keys are loaded but change nothing
(`sizeAllBinariesAna`, `standardMaxSecondaryNumber`,
`inductionMaxSecondaryNumber`); they stay listed, marked unused, because the
shipped configs state them.
"""

# Value types of MPL argument slots, in the order the GUI lists them, with
# the words a reader understands.
VALUE_TYPES = [
    ("(1)", "number", "an element of the base set N, such as 0, n or s(n)"),
    ("P(1)", "set of numbers", "a subset of N, such as an interval [0, n]"),
    ("P(x(1)(1))", "function or sequence", "a relation on N x N, such as the successor s or a sequence f"),
    ("P(x(1)(x(1)(1)))", "binary operation", "an operation N x N -> N, such as + or *"),
]

# The notation of the examples the GUI's explanations carry.
NOTATION = ("Examples write a + b = c for in3[a,b,c,+] (a · b = c for in3[a,b,c,*]), s(x) = y for in2[x,y,s] "
            "(s the successor, id the identity), x ∈ X for in[x,X], a = b for =[a,b], n ≤ m for preorder[N,+,n,m], "
            "M = [n, m] for interval[N,+,n,m,M], M = {a, b} for EnumerationSet2[a,b,M] and f: X → Y for fXY[f,X,Y]. "
            "A conjecture is written premises ⇒ conclusion; its anchor is left out.")

INT = "int"
BOOL = "bool"
INT_LIST = "int_list"
STR_LIST = "str_list"
TYPE_INT = "type_int"      # one integer per value type
TYPE_PAIR = "type_pair"    # one [complexity, arity sum] pair per value type
TYPE_SET = "type_set"      # a choice of value types, one check box each


def _p(key, kind, default, group, label, help_text, values, examples, incubator_only=False, value_range=None):
    """@brief One parameter entry: what it does, the main run's values and examples of its effect.

    @details
    An entry may state the range of its values (`value_range`): the help
    text then ends with the sentence naming it, and the run's compile refuses
    a value outside it (`compiler.check_parameter`), so the page reports the
    value while it is edited instead of the native loader stopping on it at
    Save.  The entry keeps the range as its field `range` (None when it
    states none).

    @param key The config key.
    @param kind The value kind (INT, BOOL, INT_LIST, STR_LIST, TYPE_INT, TYPE_PAIR, TYPE_SET).
    @param default The loader's default for an absent key.
    @param group The heading the GUI lists the entry under.
    @param label The entry's name in the GUI.
    @param help_text What the parameter does.
    @param values The values the main run's batches use.
    @param examples At least one example of the effect, in the notation of NOTATION.
    @param incubator_only Whether only an incubator batch uses the setting: it serves the incubator's work, ground
        facts for the counterexample filter, and a main config made as a copy of an incubator's drops it (the run
        page's New config). Such a copy generates conjectures, so it also drops `skip_ce_filter`, which a main
        config sets only when it generates none (FTA1, FTA2, ENT1 and ENT2).
    @param value_range The smallest and the largest value allowed, both included, as a pair of whole numbers, for an
        INT entry whose loader bounds its value; None for an entry that states no range.
    @return The entry as the GUI reads it.
    @invariant A range belongs to an INT entry and is a pair of whole numbers, the smallest first (asserted).
    """
    assert examples and all(examples), f"{key}: every explanation carries an example"
    if value_range is not None:
        assert kind == INT and len(value_range) == 2 and all(type(v) is int for v in value_range)             and value_range[0] <= value_range[1], f"{key}: a range is two whole numbers of an int entry, the smallest first"
        help_text += f" Allowed range {value_range[0]} to {value_range[1]}."
    return {"key": key, "kind": kind, "default": default, "group": group, "label": label,
            "help": help_text, "values": values, "examples": list(examples), "incubator_only": incubator_only,
            "range": None if value_range is None else list(value_range)}


# The conjecturer builds a conjecture as a chain of atoms (premises and conclusion; the anchor
# is not counted): it starts from the conclusion and adds premises in front. A variable an
# added atom shares with the chain is bound; the variables left open are set by the anchor
# (0, 1, N, s, +, ...) when the chain is finished.
CONJECTURER_PARAMETERS = [
    _p("min_number_simple_expressions", INT, 2, "Size of a conjecture",
       "Fewest atoms",
       "Only 1 and 2 differ. 1 adds a pass that emits single atoms whose variables are all objects of the "
       "anchor; 2 or more switches that pass off. A larger value does not suppress conjectures of two atoms.",
       "1 in IncubatorPeano1, IncubatorPeano2, IncubatorGauss1, IncubatorGauss2, IncubatorFTA1 and IncubatorFTA2; "
       "2 in the other batches.",
       ["1 (IncubatorPeano1): the single atom s(a) = b yields the conjecture s(4) = x ⇒ x = 5.",
        "2 (Peano): no single atoms; the smallest conjectures have two atoms, such as a + b = c ⇒ b + a = c."]),
    _p("max_number_simple_expressions", INT, 0, "Size of a conjecture",
       "Most atoms",
       "The largest number of atoms (premises and conclusion) in one conjecture. Every further atom multiplies "
       "the number of candidates and the run time. Below 2 only the single-atom pass runs.",
       "Peano 5, Gauss, ENT1, ENT2, HWD1, HWD2, HWD3 and FTA2 4, FTA1 and FTAD 6, IncubatorGauss3 2, IncubatorFTA2 3, the other incubators 1.",
       ["5 (Peano): distributivity, d + e = f, g · d = a, g · e = b, g · f = c ⇒ a + b = c, has five atoms and "
        "can be built; with 4 it cannot."]),
    _p("max_number_args_expr", INT, 0, "Size of a conjecture",
       "Variables left for the anchor",
       "How many of a finished chain's variables in combinable slots, all value types together, may stay open "
       "and be set by the anchor (to 0, 1, N, ...). A variable shared between atoms is bound and not counted. "
       "The single-atom pass ignores it.",
       "Peano, ENT1, ENT2, HWD1, HWD2, HWD3 and FTA2 2, FTA1 and FTAD 4, Gauss 1, IncubatorGauss3 3, IncubatorFTA2 9, the single-atom incubators 1.",
       ["3 (IncubatorGauss3): M = {0, 1} ⇒ M = [0, 2] leaves 0, 1 and 2 to the anchor and is kept; with 2 "
        "only M = {0, 1} ⇒ M = [0, 1] remains.",
        "1: s(0) = a, a + b = c ⇒ b + a = c leaves one variable to the anchor (the 0) and passes; "
        "s(0) = a, a + 1 = c ⇒ 1 + a = c leaves two (0 and 1) and is rejected."]),
    _p("operator_threshold", INT, 0, "Size of a conjecture",
       "Chain check from this many operators",
       "From this many operator atoms on (one fewer while a number is still left for the anchor), each input of "
       "the last operator atom may occur in at most one other operator atom, and there only as its result. "
       "Independently, the last operator atom's result may occur in other operator atoms only as their result. "
       "An absent value is 0, which applies the check to every chain.",
       "5 in every batch.",
       ["5: a + b = c, d + e = f, g · d = a, g · e = b ⇒ g · f = c has five operator atoms and is rejected: the "
        "conclusion's input g is also an input of g · d = a.",
        "5: the reverse, d + e = f, g · d = a, g · e = b, g · f = c ⇒ a + b = c, passes: a and b occur once "
        "more each, as a result."]),
    _p("max_operator_output_uses", INT, 1, "Size of a conjecture",
       "Uses of an operator's result as inputs",
       "At most how many operator atoms may read the result of another single operator atom as an input (at least 1). "
       "Default 1 keeps operator terms tree-structured so intermediate sums and products cannot branch across multiple "
       "atoms; raising it allows shared sub-expressions such as s(a) = b reused in two atoms while still forbidding "
       "mixed self-loops and comparisons of reused intermediate outputs.",
       "1 in Peano, Gauss, ENT1, ENT2, HWD1, HWD2, HWD3, FTA2 and incubators; 2 in FTA1 and FTAD.",
       ["1: a + b = c, c · d = e, c + f = g is rejected because the sum c is an input of two operators; "
        "with 2 it passes.",
        "2: s(a) = b, in2[b,c,P], limitSequence[N,+,a,P,Q] ⇒ appendToSequence[b,c,Q,P] passes because b feeds two "
        "downstream operator inputs."]),
    _p("max_values_for_def_sets", TYPE_INT, {}, "Definition-set limits",
       "Variables left for the anchor, per type",
       "For each value type: how many of a finished chain's variables in combinable slots may stay open and be "
       "set by the anchor (0, 1, ... for numbers, N for sets). Bound variables are not counted. List every type: "
       "only listed types size the anchor table, and with no type listed almost nothing is generated.",
       "Peano: numbers 2, functions 1, other types 0. Gauss, ENT1, ENT2, HWD1, HWD2, HWD3, FTA2 and the other incubators: numbers 1, "
       "sets 1, other types 0; IncubatorGauss3: numbers 3, sets 1; IncubatorFTA1: numbers 4, sets 1; IncubatorFTA2: "
       "numbers 7, sets 2, functions 2; FTA1 and FTAD: numbers 2, sets 2, functions 1.",
       ["numbers 3 (IncubatorGauss3): M = {0, 1, 2} ⇒ M = [0, 2] has three numbers set by the anchor and is "
        "kept; with 2 it is rejected."]),
    _p("max_values_for_uncomb_def_sets", TYPE_INT, {}, "Definition-set limits",
       "Fixed slots, per type",
       "For each value type: how many fixed (non-combinable) slots of that type a conjecture may contain. Each "
       "holds its own variable until the anchor sets it, so two + slots count twice. 0 keeps every MPL with "
       "such a slot out of conjectures of two or more atoms.",
       "Peano: operations 5, functions 2, sets 2, numbers 0. Gauss, ENT1, ENT2, HWD1, HWD2, HWD3 and FTA2: operations 4, other types 3. "
       "FTA1 and FTAD: operations 8, functions 3, numbers 6, sets 6. Incubators: operations 3, functions 3, sets 2, numbers 2 "
       "(IncubatorGauss3 numbers 0, IncubatorFTA2 numbers 14).",
       ["operations 2: a + b = c ⇒ b + a = c has two operation slots, both +, and is kept; with 1 it is "
        "rejected.",
        "functions 2 (Peano): s(a) = b, s(c) = d, e + b = d ⇒ e + a = c uses s twice and is kept."]),
    _p("max_values_for_def_sets_prior_connection", TYPE_INT, {}, "Definition-set limits",
       "Open variables when an atom is added",
       "Checked each time an atom is added: the variables of this type in combinable slots still open in the "
       "growing chain, plus those of the new atom, counted before they are joined, may not exceed this "
       "number; otherwise that step is skipped.",
       "Peano: numbers 7, functions 1, other types 0. Gauss, FTA1, ENT1, ENT2, HWD1, HWD2, HWD3, FTAD, FTA2, the Gauss incubators and "
       "IncubatorFTA1: numbers 7, sets 3, functions 4; IncubatorFTA2: numbers 11, sets 4, functions 4. "
       "Peano incubators: numbers 10, sets 3, functions 4, unused since they build single atoms only.",
       ["numbers 7 (Peano): a + b = c, c + d = e ⇒ e + f = g has five open numbers (c and e are bound); "
        "adding s(x) = y makes 7 and is tried, adding x + y = z makes 8 and is skipped."]),
    _p("max_complexity_if_anchor_parameter_connected_building", TYPE_INT, {}, "Definition-set limits",
       "Most atoms with an anchor object",
       "If a chain leaves a variable of this type for the anchor to set (0 or 1 for numbers, + or · for "
       "operations), the chain may have at most this many atoms. Checked while conjectures are built, before "
       "the anchor is attached.",
       "Peano, Gauss, ENT1, ENT2, HWD1, HWD2, HWD3 and FTA2: numbers 4, other types 10; FTA1 and FTAD: numbers 6, other types 10.",
       ["numbers 4 (Peano): 0 + a = b, b + c = d, d + e = f, c + e = g ⇒ a + g = f has five atoms and a "
        "number set to 0, so it is rejected.",
        "operations 10 (Peano): distributivity, five atoms whose + and · come from the anchor, passes."]),
    _p("max_complexity_if_anchor_parameter_connected_finished", TYPE_PAIR, {}, "Definition-set limits",
       "Most atoms and arguments with an anchor object",
       "Checked on the finished conjecture, after the anchor is attached, as a pair [atoms, arguments]: a conjecture is rejected only if it has more atoms than the first number, its atoms "
       "have more arguments in total than the second, and an anchor object of this type occurs in it. An "
       "argument limit of 100 switches the check off.",
       "Peano: numbers [2, 10]. Gauss: numbers [4, 100], that is, off. FTA1 and FTAD: numbers [6, 10]. "
       "ENT1, ENT2, HWD1, HWD2, HWD3 and FTA2: numbers [1, 6]. Every other entry [10, 100].",
       ["numbers [2, 10] (Peano): a + b = c, b = c ⇒ 0 = a has three atoms but 4 + 2 + 2 = 8 arguments and "
        "is kept.",
        "numbers [2, 10] (Peano): a + 0 = b, b + c = d ⇒ a + c = d has three atoms, 12 arguments and the "
        "anchor's 0, so it is rejected."]),
    _p("max_distinct_anchor_values_per_type", TYPE_INT, {}, "Definition-set limits",
       "Different anchor objects per type",
       "How many different anchor objects of a type may appear in the atoms after the anchor (existence "
       "conclusions included). Empty means no limit.",
       "Peano: numbers 1, sets 1, functions 1, operations 2. Gauss, ENT1, ENT2, HWD1, HWD2, HWD3 and FTA2: numbers 2, sets 1, "
       "functions 2, operations 2; FTA1 and FTAD: numbers 3, sets 1, functions 2, operations 2.",
       ["numbers 1 (Peano): a + 0 = b ⇒ 0 + a = b is kept; 0 + a = b ⇒ 1 · a = b is rejected, since it uses "
        "both 0 and 1."]),
    _p("max_size_mapping_def_set", INT, 0, "Technical tables",
       "Sharing table size",
       "The largest number of open variables of one value type, growing chain and new atom together, for which "
       "the generator tries every way of sharing them when it adds an atom. Above it, no variable of that type "
       "is shared in that step; below 2, atoms never share variables.",
       "10 in IncubatorFTA2, 7 in every other batch.",
       ["7: a chain with four open numbers plus the new atom x + y = z makes seven, so every way of sharing "
        "them is tried; with eight none would be shared."]),
    _p("max_size_binary_list", INT, 0, "Technical tables",
       "Bound-or-open table size",
       "When an atom is added, each variable it shares with the chain is either bound there or kept open for "
       "later atoms; the precomputed table covers up to (value − 1) shared variables per step. Keep it above "
       "the most combinable slots of any MPL (in3 has 3); 0 builds no conjecture of two atoms.",
       "8 in every batch.",
       ["3: a + b = c ⇒ b + a = c cannot be built, since the added atom shares a, b and c; 4 is enough for "
        "Peano."]),
    _p("incubator_mode", BOOL, False, "Incubator facts",
       "Incubator generation",
       "Lets a number repeat inside one atom, restates an operator conclusion with a fresh result and skips the "
       "case-split conjectures. The single atoms themselves come from Fewest atoms 1. Incubator batches also "
       "switch on the prover's incubator mode.",
       "On in IncubatorPeano1, IncubatorPeano2, IncubatorGauss1, IncubatorGauss2, IncubatorGauss3, IncubatorFTA1 and IncubatorFTA2.",
       ["On (IncubatorPeano1): 4 + 4 = 8 can be formed, written 4 + 4 = x ⇒ x = 8.",
        "On (IncubatorGauss3): general conjectures such as M = {0, 1} ⇒ M = [0, 1] are still built."],
       incubator_only=True),
    _p("simple_facts_parameters", INT_LIST, [], "Incubator facts",
       "Fact files for the counterexample filter",
       "For each number n the batch prepares a file of the incubator's facts whose numbers are at most n. The "
       "counterexample filter refutes conjectures with these facts.",
       "Peano incubators [5, 6], Gauss incubators and IncubatorFTA2 [5], IncubatorFTA1 [15], Gauss, FTA1, ENT1, ENT2, HWD1, HWD2, HWD3, FTAD and FTA2 [6], Peano none.",
       ["[5, 6] (Peano incubators): one file with the facts up to 5, such as 2 + 3 = 5, and one up to 6, "
        "which adds facts such as 3 + 3 = 6."]),
    _p("fact_variable_kinds", STR_LIST, [], "Incubator facts",
       "Copy letters for facts",
       "When incubator facts become the counterexample filter's facts, each number gets a name: i2 for 2. "
       "With the one letter i every number has one name, and the filter gives two variables of a conjecture "
       "one value through copies of the conjecture's rule. Each further letter writes the facts again under "
       "copy names (j2, k2), the earlier way to give two variables one value; the filter no longer needs "
       "them, and its table grows with them. Empty means i, j, k.",
       "IncubatorPeano1, IncubatorPeano2, IncubatorGauss1, IncubatorGauss2, IncubatorGauss3, IncubatorFTA1 and IncubatorFTA2: i.",
       ["i: the fact 1 + 1 = 2 is written once, as i1 + i1 = i2.",
        "i, j: 1 + 1 = 2 is written four times with two names of 1, such as i1 + j1 = i2, and never as "
        "i1 + i1 = i2."],
       incubator_only=True),
    _p("anchor_fact_letter", BOOL, False, "Incubator facts",
       "Extra name for the anchor's numbers",
       "For fact tables with several copy letters only. On: the numbers the anchor names (0, 1 and 2 in "
       "AnchorFTA) also take the letter after the last copy letter (l after i, j, k), so the table grows. "
       "A table with the one letter i names every number once and takes no extra letter: the run stops if "
       "this is on there.",
       "Off in every incubator.",
       ["On with i, j, k: 0 + 0 = 0 is also written i0 + k0 = l0.",
        "Off with i: 0 + 0 = 0 is written once, as i0 + i0 = i0."],
       incubator_only=True),
    _p("commutative_operators", STR_LIST, [], "Symmetry",
       "Commutative operators",
       "Anchor arguments named here are operators whose two inputs may trade places. The run's compile adds "
       "each law, a + b = c ⇒ b + a = c, to the batch's supplied conjectures, and the run stops if the batch "
       "does not prove it. The conjecturer then keeps one conjecture per statement: spellings that differ "
       "only by swapped inputs of such an operator, and the two directions of a contrapositive pair, count "
       "once. An open variable (a number in one premise only) must then be an input of such an operator. "
       "Empty: no fold.",
       "FTA1, ENT1, ENT2, HWD1, HWD2, FTAD, FTA2 and HWD3: +, *. Every other batch: none.",
       ["+, * (FTAD): a + c = d, b + c = e, a ≤ b ⇒ d ≤ e and c + a = d, c + b = e, a ≤ b ⇒ d ≤ e are "
        "one conjecture.",
        "+, * (FTAD): a + b = c, b ≰ a ⇒ a ≤ c and a + b = c, a ≰ c ⇒ b ≤ a are one conjecture."]),
    _p("equivalence_round", BOOL, False, "Symmetry",
       "Merge equivalent literals",
       "On: after generating, the conjecturer looks for literals with the same truth table on the counterexample "
       "facts, such as b ≰ a and a < b, or ¬(0 = c) and 1 ≤ c. For each such pair it writes two lemmas, one per "
       "direction, with x ∈ ℕ premises where a negated literal says nothing about a variable being a number. "
       "Before the batch's main run, a round of the batch's own prover tries to prove them; a lemma an earlier "
       "batch proved on this anchor, or on an anchor a proved connection extends, needs no proof. A pair proved "
       "both ways merges: of conjectures that state the same up to "
       "such pairs, one stays (fewest premises, then most literals in the positive form, then the smallest "
       "text), and a conjecture whose conclusion equals one of its premises up to such a pair is dropped. A "
       "literal is merged only where the premises show its variables are numbers, before and after the merge. "
       "The proved lemmas join the "
       "batch's theorems. Literals true or false for every number (x ∈ ℕ, 1 ∣ x) are never merged, and the "
       "typed second, totality, trichotomy and asymmetry conjectures are left as written. Only a batch that "
       "generates conjectures, no incubator. Off: no round and no merge.",
       "On in FTAD. Every other batch: off.",
       ["On (FTAD): a + b = c, ¬(0 = b) ⇒ a < c and a + b = c, 1 ≤ b ⇒ a < c are one conjecture; the second "
        "stays.",
        "On (FTAD): a ∈ ℕ, ¬(0 = a) ⇒ 1 ≤ a is dropped: its conclusion is its premise up to the pair, a lemma "
        "the round proves."]),
    _p("cancellative_operators", STR_LIST, [], "Symmetry",
       "Cancellative operators",
       "Anchor arguments named here are operators whose result and one input fix the other input: a + t = c "
       "and a + u = c give t = u. Before the prover names a new value that an existence promises in an input "
       "of such an operator, it looks for a known value there; if that value already satisfies the whole "
       "existence, no new name is made. The result of an operator is looked up in every batch, since it is "
       "always unique. A wrong entry costs no correctness: a known value that satisfies the existence can "
       "always stand in for a new name. Empty: only results are looked up.",
       "FTA1, ENT1, ENT2, HWD1, HWD2, HWD3, FTAD and FTA2: +. Every other batch: none.",
       ["+ (FTA1): a ≤ c promises a t in N with a + t = c; when a + 0 = c is known, the prover uses 0 and "
        "makes no new name.",
        "* is not cancellative: 0 · t = 0 holds for every t, so the input of a product is never looked up."]),
    _p("operator_units", STR_LIST, [], "Operator laws",
       "Units of operators",
       "Entries op=e name two anchor arguments: an operator and the number that leaves every number unchanged on "
       "both sides, e op x = x = x op e. With Zeros of operators it switches on the settled shapes: the "
       "conjecturer drops a conjecture whose conclusion holds for every number beside a premise other than a "
       "typing x ∈ ℕ, a conjecture with a premise that holds for every number, and a conjecture whose conclusion "
       "the definition settles through one premise beside further premises. A relation defined as n op p = m for "
       "some p (≤ over +, ∣ over ·) holds for every number when n is the unit, when n and m are equal, or when m "
       "is the zero. Empty with Zeros of operators: no settled shapes.",
       "FTA1 and FTAD: +=i0, *=i1. Every other batch: none.",
       ["+=i0, *=i1 (FTAD): a · b = c, 1 ≤ d ⇒ 1 ∣ d is dropped (1 ∣ d holds for every number); d ∈ ℕ ⇒ 1 ∣ d stays.",
        "+=i0, *=i1 (FTAD): a + b = c, 1 ∣ c ⇒ a ≤ c is dropped (the premise 1 ∣ c holds for every number); "
        "a · b = c, b ≤ a ⇒ a ∣ c is dropped (a · b = c alone settles a ∣ c); a · b = c ⇒ a ∣ c stays."]),
    _p("operator_zeros", STR_LIST, [], "Operator laws",
       "Zeros of operators",
       "Entries op=z name two anchor arguments: an operator and the number that absorbs it on both sides, "
       "z op x = z = x op z. A relation defined as n op p = m for some p then holds for every number when m is "
       "the zero. See Units of operators.",
       "FTA1 and FTAD: *=i0. Every other batch: none.",
       ["*=i0 (FTAD): a · b = c ⇒ c ∣ 0 is dropped, since c ∣ 0 holds for every number."]),
]

# Prover terms the examples use: a witness is a new name the prover introduces for a value it knows
# exists (u for the result of a + b); a rule is a proved theorem used to derive facts, and its
# premises include the anchor premise every theorem starts with.
PROVER_PARAMETERS = [
    _p("maxIterationNumberProof", INT, 30, "Proof effort",
       "Proof iterations",
       "How many inference rounds each proof block may run. More rounds reach longer proofs and cost time.",
       "Peano 22, Gauss 35, FTA1, FTAD and FTA2 250, ENT1, ENT2, HWD1, HWD2 and HWD3 200, IncubatorGauss3 and IncubatorFTA2 17, the other incubators 50.",
       ["22 (Peano): every proof block stops after 22 rounds; a statement that only a longer chain of steps "
        "reaches stays unproved there."]),

    _p("sizeAllBinariesAna", INT, 10, "Proof effort",
       "Analysis table (unused)",
       "No effect: the prover reads the value but nothing uses it. It stays so that existing config files load.",
       "10 in Peano, Gauss, FTA1, ENT1, ENT2, HWD1, HWD2, HWD3, FTAD and FTA2, 14 in the incubators.",
       ["10 and 14 give the same run."]),
    _p("maxSizeDefSetMapping", INT, 5, "Proof effort",
       "Equal-name positions per fact",
       "When names are known to be equal, the prover restates a fact with every combination of them in the "
       "positions they hold, but only for facts with at most (this value − 1) such positions. A larger fact is "
       "not restated; renaming to one representative still happens.",
       "5 everywhere.",
       ["5: from x = y and x + x = z (two positions) the prover also states x + y = z, y + x = z and y + y = z; "
        "at 2 it restates nothing.",
        "2: x + 3 = z (one position) still becomes y + 3 = z."]),
    _p("maxSizeTargetSetMapping", INT, 12, "Proof effort",
       "Equal names per class",
       "Facts are restated through a class of equal names only while the class has at most (this value − 1) "
       "names. The work grows as (names in the class) to the power of (positions in the fact).",
       "12 in Peano, Gauss, FTA1, ENT1, ENT2, HWD1, HWD2, HWD3, FTAD and FTA2, 16 in the incubators.",
       ["12: eleven names known to be equal still restate facts about them; once a twelfth joins the class, "
        "nothing is restated through it.",
        "12: a fact with 4 positions in a class of 11 names yields 11⁴ = 14,641 variants to check."]),
    _p("minNumOperatorsKey", INT, 2, "Proof effort",
       "Operations before a rule may request",
       "A rule may ask for the missing result of one of its operation premises, so that the prover introduces a "
       "witness for it, only if it has more than this many premises a op b = c and either an operation "
       "conclusion or a relation premise such as ≤. Firing itself is not affected.",
       "2 everywhere.",
       ["2: associativity a + b = d, d + c = e, b + c = f ⇒ a + f = e (three sums) requests b + c once "
        "a + b = d and d + c = e are known; at 3 it no longer requests.",
        "Commutativity a + b = c ⇒ b + a = c (one sum) never requests."]),
    _p("maxNumberFilteredStatements", INT, 16384, "Proof effort",
       "Facts matched per round",
       "In each proof block and round, rule matching considers at most this many usable facts, in the order the "
       "block learned them; later facts take no part in that round.",
       "16384 (32768 in FTA1 and FTAD), set explicitly in FTA1, FTA2, ENT1, ENT2, HWD1, HWD2, HWD3 and FTAD.",
       ["16384: a block with 20,000 usable facts matches rules against the first 16,384 only.",
        "In one AnchorFTA proof the needed fact was number 9,452 of 13,405: a limit of 8,192 left it out, 16,384 "
        "includes it."],
       # The prover's loader allows 1 to ExecutionParameters::MAX_FILTERED_POSITION_CODE (UINT16_MAX): a fact's
       # place among the matched facts is a 16-bit code (ProverInitialization::initialize).
       value_range=(1, 65535)),
    _p("maxIterationNumberVariable", INT, 1, "Witnesses",
       "Witness generations",
       "How many generations of witnesses for operation results may build on each other. A witness made from "
       "witness-free facts has generation 0, one made from a generation-g witness has generation g + 1; facts "
       "above the limit are neither stored, matched nor admitted.",
       "1 everywhere, 2 in IncubatorGauss3 and IncubatorFTA2, 3 in ENT2.",
       ["1: the prover may name u = a + b (generation 0) and v = u + c (generation 1), but not v + d "
        "(generation 2); at 2 it may."]),
    _p("maxNumberSecondaryVariables", INT, 2, "Witnesses",
       "Witnesses per fact and firing",
       "The most witness mentions one stored fact may contain, and the most different witnesses the facts of one "
       "rule firing may name together. Witnesses made for an induction step are exempt.",
       "2 everywhere.",
       ["2: u + 3 = v is kept; u + v = w and u + u = v are not (three mentions each).",
        "2: a rule may fire on s(u) = v together with v + 3 = 9 (witnesses u, v), not on s(u) = v together with "
        "v + w = 9 (u, v, w)."]),
    _p("maxNumberSecondaryVariablesOrint", INT, 2, "Witnesses",
       "Witnesses per firing in an OR branch",
       "Replaces the per-firing limit above when all facts of a firing sit in one branch that proves one side "
       "of an “A or B” goal; the per-fact limit stays. A value at or below the standard limit changes nothing.",
       "2, raised to 3 in IncubatorGauss3 and IncubatorFTA2.",
       ["3: s(u) = v and v + w = 9 may feed one rule inside the branch proving one side of “n = 0 or n has a "
        "predecessor”, and nowhere else."]),
    _p("standardMaxSecondaryNumber", INT, 1, "Witnesses",
       "Recorded witness cap (unused)",
       "Stored with each witness request but never enforced; the enforced limit is Witnesses per fact and "
       "firing.",
       "1 everywhere.",
       ["1 and 3 admit the same witnesses."]),
    _p("maxIntegrationDepth", INT, 1, "Witnesses",
       "Goal-driven witness depth",
       "How many layers of goal-driven witnesses may build on one another. Such a witness names the value of a "
       "“there exists” fact because a goal needs it; one taken from a fact that mentions a depth-k witness has "
       "depth k + 1. Witnesses for assumptions are exempt.",
       "1 (the default) everywhere.",
       ["1: from “there is d with d | n and d > 1” a goal may get d (depth 0), and from “there is e with e | d "
        "and e prime” it may get e (depth 1); a witness from a fact about e (depth 2) needs 2."]),
    _p("minLenLongKey", INT, 5, "Witnesses",
       "Premises before a proof-internal rule may request",
       "A rule made inside a proof from a known “for all” statement may request a missing operation result only "
       "from this many premises on. Theorems never qualify by length, since they carry the anchor premise.",
       "5 everywhere.",
       ["5: a known “for all x, y, z: five conditions ⇒ q” becomes a five-premise rule that may request a "
        "missing sum; at 6 it may not."]),
    _p("maxLenHypoKey", INT, 2, "Witnesses",
       "Rule length on trial facts",
       "The longest rule, anchor premise counted, that may fire on facts the prover assumes on trial while it "
       "prepares a goal (it assumes the goal's parts to see what follows).",
       "2 everywhere.",
       ["2: commutativity, anchor ∧ a + b = c ⇒ b + a = c, may fire on a trial fact; associativity, the anchor "
        "and three premises, may not. At 3 rules with two premises besides the anchor fire too."]),
    _p("weak_induction", BOOL, True, "Induction",
       "Weak induction",
       "Prove a statement for n from the same statement for the predecessor of n.",
       "On everywhere (FTA1, ENT1, ENT2, HWD1, HWD2, HWD3, FTAD and FTA2 set it explicitly; off in IncubatorFTA1).",
       ["To prove 0 + n = n for every n: prove 0 + 0 = 0, then 0 + s(m) = s(m) from 0 + m = m."]),
    _p("strong_induction", BOOL, False, "Induction",
       "Strong induction",
       "Prove a statement for n from the same statement for every m < n.",
       "On only in FTA1, ENT1, ENT2, FTAD and FTA2, together with weak induction.",
       ["Every n ≥ 2 has a prime factor: assume it for every m < n; if n = a · b with 2 ≤ a < n, a prime factor "
        "of a divides n."]),
    _p("inductionMaxAdmissionDepth", INT, 1, "Induction",
       "Witness generations for induction and goals",
       "The witness-generation limit for values requested by an induction hypothesis or by a goal of the form "
       "a op b = c. A value above Witness generations adds nothing, since such facts are not stored.",
       "1 everywhere.",
       ["1: the step hypothesis requests a name for u + k, where u names n + m (generation 0); the new name has "
        "generation 1, admitted at 1 and refused at 0."]),
    _p("inductionMaxSecondaryNumber", INT, 2, "Induction",
       "Recorded induction witness cap (unused)",
       "Stored with induction and goal requests but never enforced.",
       "2 everywhere.",
       ["2 and 5 give the same run."]),
    _p("try_contradiction", BOOL, False, "Contradiction and cases",
       "Refute negative conjectures",
       "Open a contradiction block for negative conjectures: assume the positive statement and look for a "
       "contradiction.",
       "On in every batch except Peano, FTA1, ENT1, ENT2, HWD1, HWD2, HWD3, FTAD and FTA2.",
       ["The negative conjecture s(a) ≠ 0 is proved by assuming s(a) = 0 and deriving a contradiction."]),
    _p("try_contradiction_negated_head", BOOL, False, "Contradiction and cases",
       "Proof by contradiction",
       "Every conjecture also gets a block that assumes the negated conclusion and looks for a contradiction.",
       "On in Peano, Gauss, IncubatorPeano2, IncubatorFTA1, FTA1, ENT1, ENT2, HWD1, HWD2, HWD3, FTAD and FTA2.",
       ["For a + b = c ⇒ b + a = c the prover also assumes b + a ≠ c and searches for a contradiction."]),
    _p("max_or_depth", INT, 1, "Contradiction and cases",
       "Nested case splits",
       "How deep case splits on a known “A or B” may nest; 1 means no case split inside a case. Branches that "
       "prove one side of an “A or B” goal do not count, and the flat rules of the OR apply at every depth.",
       "1 everywhere.",
       ["1: “m = 0 or s(k) = m” splits a proof into two cases; inside the case s(k) = m a further “k = 0 or "
        "s(j) = k” opens no cases, though k ≠ 0 ⇒ k has a predecessor still applies. At 2 it opens."]),
    _p("ban_disintegration", BOOL, False, "Contradiction and cases",
       "No witnesses for derived existences",
       "Derived “there exists” facts get no witness (assumptions still do), and the goal-directed steps built "
       "on such witnesses are off; the batch also skips compression.",
       "On in IncubatorPeano1, IncubatorPeano2, IncubatorGauss1, IncubatorGauss2 and IncubatorFTA1, "
       "off in IncubatorGauss3 and IncubatorFTA2.",
       ["When a rule derives 3 ≤ 5 (there is k with 3 + k = 5), the prover normally names k and adds "
        "3 + k = 5; with this on it does not."],
       incubator_only=True),
    _p("axed_anchor_exception", BOOL, False, "Contradiction and cases",
       "Keep the renamed-anchor copy",
       "When a theorem mentions an anchor constant such as 0 or 1, the prover adds a copy of the anchor with "
       "that constant renamed, so anchor theorems treat it as an ordinary number. On: a positive anchor fact "
       "carrying such a renamed name is kept instead of dropped. Widens the search a lot. Has no effect in an "
       "incubator batch, which makes no renamed-anchor copy.",
       "On in IncubatorPeano1, IncubatorPeano2, IncubatorGauss1, IncubatorGauss2, IncubatorGauss3, IncubatorFTA1 and IncubatorFTA2.",
       ["IncubatorGauss3: a bridge theorem derives the Peano anchor with 1 renamed; kept, it lets Peano's "
        "a ≤ b ∧ b ≤ a ⇒ a = b fire on facts about 1 and 2. Off, no such firing was measured."]),
    _p("mirror_refutation", BOOL, True, "Counterexample filter",
       "Mirror refutation",
       "When the filter refutes an operator-only conjecture, its reverse direction is dropped too, without a "
       "test of its own. A heuristic: a true reverse would be dropped as well.",
       "On in Peano, Gauss, FTA1, ENT1, ENT2, HWD1, HWD2, HWD3, FTAD, FTA2 and the incubators.",
       ["1 + 1 = 2 but 1 · 1 = 1 refutes a + a = b ⇒ a · a = b, so the reverse a · a = b ⇒ a + a = b is "
        "dropped with it."]),
    _p("never_fired_definition_sets", TYPE_SET, [], "Counterexample filter",
       "Drop never-fired conjectures over",
       "A conjecture the filter does not refute but whose rule never fired has no fact instance of its premises: "
       "its premises never hold together for the numbers of the fact files, so it is vacuous there. The facts name "
       "numbers only, so the filter can judge only a conjecture whose variables, the anchor's objects aside, are "
       "all of the value types ticked here; such a conjecture is dropped when its rule fired nothing. A conjecture "
       "with a variable of another type, or whose conclusion is not a single atom, is kept. Nothing ticked: no "
       "conjecture is dropped this way.",
       "Number, set and function ticked in FTA1, FTAD and FTA2; nothing ticked elsewhere.",
       ["Number ticked (FTAD): ¬(0 ≤ a), b + c = a ⇒ … never fires, since every number is at least 0, and is "
        "dropped; a + b = c ⇒ a ≤ c fires on every addition fact and stays.",
        "A conjecture about a set A of numbers, such as b ∈ A, b ≤ a ⇒ A has a minimum, is never judged: the "
        "facts hold no sets, so its rule cannot fire."]),
    _p("skip_ce_filter", BOOL, False, "Counterexample filter",
       "Skip the filter",
       "Do not run the counterexample filter at all.",
       "On in the incubators, which produce the facts the filter uses, and in FTA1, FTA2, ENT1 and ENT2, main "
       "batches without a conjecturer: their supplied conjectures need no filter.",
       ["On (IncubatorPeano1): its conjectures go to the prover untested; it makes the facts that later test "
        "Peano's conjectures.",
        "On (ENT2): its supplied conjectures go to the prover untested."],
       incubator_only=True),
    _p("redundancy_filter_hash_bursts", INT, 0, "Counterexample filter",
       "Conjecture filter rounds",
       "After the counterexample filter, drop the conjectures that say nothing new. Each survivor gets check "
       "blocks with the earlier batches' theorems as rules: one per premise, holding the other premises, and one "
       "holding every premise. A premise the other premises derive makes the conjecture redundant and drops it. "
       "Premises that make one of its variables equal to a number the anchor names (such as 0, 1 or 2) keep it "
       "only when its conclusion equates one of its variables with such a number, since every other true "
       "conclusion follows from the premises and that equation; otherwise, premises that make two of its "
       "variables equal make it self-cancelling and drop it. Of the survivors, a conjecture is then dropped "
       "when another survivor reaches the same conclusion from some of its premises (fewer of them), its "
       "variables renamed one to one and the inputs of a commutative operator in either order; a supplied "
       "conjecture is never dropped this way. "
       "The check blocks run "
       "again at every pause in which the batch compresses its proved lemmas, with those lemmas as rules too, "
       "and retire the conjectures still open that they find useless. The value is the number of inference "
       "rounds per check block; 0 turns the filter off. Only a batch with earlier theorems can use it.",
       "3 in Gauss, FTA1, FTAD and FTA2; 0 elsewhere.",
       ["3: a + b = c, d + b = c ⇒ a ≤ d is dropped: the cancellation law makes a and d equal.",
        "3: 2 ≤ a, 1 ≤ a ⇒ … is dropped: 1 ≤ a follows from 2 ≤ a, since s(1) = 2.",
        "3: in FTAD, a + b = c, 1 ≤ b, 1 ≤ c ⇒ a < c is dropped: a + b = c, 1 ≤ b ⇒ a < c survives too and "
        "says more.",
        "3: in FTAD, a + b = c, c ≤ b ⇒ b ∣ c is retired at a pause, once the batch's own lemmas show that the "
        "premises force a = 0; a + b = c, c ≤ b ⇒ a = 0 stays and is proved."]),
    _p("incubator_mode", BOOL, False, "Incubator",
       "Incubator proving",
       "Prove ground facts the way the incubator needs them (goes with the conjecturer's incubator generation). "
       "Every batch matches its rules by the join; an incubator batch runs it on each fact in its canonical "
       "spelling only, and its other steps make no second name for a variable, no renamed-anchor copy and no "
       "rule copy.",
       "On in IncubatorPeano1, IncubatorPeano2, IncubatorGauss1, IncubatorGauss2, IncubatorGauss3, IncubatorFTA1 and IncubatorFTA2.",
       ["On (IncubatorPeano1): it proves facts such as 4 + 4 = 8 for the counterexample filter of Peano."],
       incubator_only=True),
    _p("skip_eq_classes", BOOL, False, "Incubator",
       "Skip equality classes",
       "Do not treat names known to be equal as one: a = b stays an ordinary fact, and facts are not renamed or "
       "restated through it.",
       "Off everywhere (set explicitly in the incubators).",
       ["Off: knowing x = y, x + 2 = z also serves where y + 2 = z is needed. On: y + 2 = z needs a rule that "
        "derives it."],
       incubator_only=True),
    _p("skip_compression", BOOL, False, "Compression and history",
       "Skip compression",
       "Skip compression during proof and at batch end; append the batch's proved theorems as proved. "
       "Compression removes every theorem the remaining theorems replace, or theorems included: an or theorem "
       "goes when one of its alternatives already follows from its premises, or when the remaining theorems give "
       "each of its exclusion steps and another or theorem keeps its case split. A theorem whose premises "
       "contradict each other goes too.",
       "Off in Peano, Gauss, FTA1 and FTAD; on in ENT1, ENT2, HWD1, HWD2, FTA2 and HWD3.",
       ["Off: compress the eligible pool during proof and again at batch end. On: retain its proved rows.",
        "Off: a + b ≤ d + b ∨ d ≤ a is removed. a + b ≤ d + b ∨ d < a and a ≤ d ∨ d + b < a + b give its two "
        "exclusion steps, and a proof that needs d ≤ a splits on d ≤ a ∨ a ≤ d instead.",
        "Off: a < b ⇒ 0 = a ∨ a ≤ b is removed, because a ≤ b already follows from a < b."]),
    _p("compression_min_threshold", INT, 50, "Compression and history",
       "Minimum compression threshold",
       "Start compression when the pool reaches the larger of twice the received theorem count and this minimum. "
       "Keep the threshold if fewer than three quarters survive; otherwise double it.",
       "50 by default; must be positive.",
       ["With 54 received theorems and minimum 50, the first threshold is 108."]),
    _p("max_origin_per_expr", INT, 1, "Compression and history",
       "History rows per statement",
       "How many derivation records each fact keeps per scope and block; at the limit later derivations are "
       "not recorded and the earlier ones stay. The proof writer reads these records.",
       "30 in every batch.",
       ["30: a fact derived by 40 different firings keeps the first 30 derivations; with 1 it keeps only the "
        "first, even if a later one is shorter."]),
    _p("compressor_max_origins_per_expr", INT, 30, "Compression and history",
       "History rows while compressing",
       "The same limit while the compressor runs.",
       "30 everywhere.",
       ["30: while compressing, a fact keeps at most 30 derivation records, as in proving."]),
    _p("compressor_hash_bursts", INT, 15, "Compression and history",
       "Compressor rounds",
       "Inference rounds the compressor gives each proved theorem: in a block with the other theorems as rules "
       "and this theorem's premises as facts it tries to derive the conclusion.",
       "15 (the default) everywhere.",
       ["15: 0 + a = b ⇒ b = a is derived in two rounds from commutativity and a + 0 = b ⇒ b = a, so it shows "
        "as derivable from the others; with 1 round it does not."]),
    _p("trackHistory", BOOL, True, "Compression and history",
       "Keep history",
       "Keep each fact's proof history, which the proof books, the verifier and the Lean check read. Off saves "
       "memory: the batch proves the same theorems, writes its theorem list without proof chapters, and its graph "
       "(main or incubator) gets no book, verifier or Lean check. The batches of one graph must agree; the "
       "compressor keeps its own history either way.",
       "On by default; the incubator batches of run main prove without it. Ticking it for them brings the "
       "incubator book and its verifier check back.",
       ["On: the book shows how a + 0 = a was derived, and the verifier re-checks that step.",
        "Off: the same theorems with less memory, and no book, verifier or Lean check for the batch's graph."]),
    _p("debug", BOOL, False, "Compression and history",
       "Debug output",
       "Verbose debug output.",
       "Off everywhere.",
       ["On: the prover writes detailed progress lines to its log, useful when a batch misbehaves."]),
    _p("lb_split", BOOL, True, "Parallel work and memory",
       "Split slow blocks",
       "Let a proof block that does much more work than its fair share split across the processor cores.",
       "On (set explicitly in the incubators).",
       ["On: with 16 cores, a block doing far more work than the others runs in 16 parts in the next round."]),
    _p("disable_lb_split", BOOL, False, "Parallel work and memory",
       "Never split (measurement)",
       "Run every block unsplit, for runtime measurements.",
       "Off everywhere.",
       ["On for a runtime measurement: every block runs in one piece, so its time can be measured whole."]),
    _p("min_split_work", INT, 5000, "Parallel work and memory",
       "Work needed before splitting",
       "A block splits for the next round only if its rule-matching work exceeds its fair share (all blocks' "
       "work divided by the cores) and reaches this floor. Affects speed only, never the results.",
       "The default everywhere.",
       ["16 cores and 100,000 steps in total (fair share 6,250): a block with 40,000 steps runs split next "
        "round.",
        "A lone block with 3,000 steps stays unsplit: above its fair share of 187 but below 5,000."]),
    _p("allow_ssd_deload", BOOL, True, "Parallel work and memory",
       "Page blocks to disk",
       "Allow proof blocks to be written to disk when memory runs short.",
       "On everywhere.",
       ["On: when IncubatorPeano1's proof blocks outgrow the memory pool, some are written to disk and read "
        "back when needed."]),
]

CONJECTURER_BY_KEY = {p["key"]: p for p in CONJECTURER_PARAMETERS}
PROVER_BY_KEY = {p["key"]: p for p in PROVER_PARAMETERS}
