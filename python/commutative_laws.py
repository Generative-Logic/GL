# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""The laws of a batch's declared commutative operators and the check that the batch proved them."""
from pathlib import Path


def anchor_arguments(short_mpl):
    """
    @brief The argument names of an anchor's signature.

    @details
    Reads the names between the brackets of a signature such as
    `(AnchorFTA[N,i0,s,+,*,i1,i2,id])`, in order. The anchor's numbered form
    names the same arguments `1`, `2`, ... in this order, so a name's
    position plus one is its number in every compiled conjecture.

    @param short_mpl The anchor's signature as the batch config states it (`short_mpl`).
    @return The argument names, in signature order.
    @invariant A signature without one bracket pair, or with an empty argument, asserts.
    """
    assert short_mpl.count("[") == 1 and short_mpl.count("]") == 1, f"not an anchor signature: {short_mpl!r}"
    names = short_mpl[short_mpl.index("[") + 1:short_mpl.index("]")].split(",")
    assert all(names), f"an anchor signature with an empty argument: {short_mpl!r}"
    return names


def commutative_laws(anchor, arguments, operators):
    """
    @brief The numbered law of each declared commutative operator.

    @details
    For an operator `op` of the anchor the law states, under the anchor, that
    the two inputs of `in3` over `op` may trade places:
    `(>[1..n](Anchor[1..n])(>[a,b,c](in3[a,b,c,op])(in3[b,a,c,op])))`, with
    the anchor's arguments numbered `1..n` and `a, b, c` the next three
    numbers, as the conjecturer numbers a conjecture. The run's compile adds
    these rows to the supplied conjectures of the first batch of the run that
    declares them (`configurator.compiler.run_laws`) and the pipeline asserts
    after that batch that every one was proved (`assert_laws_proved`), so the
    conjecturer's fold of input swaps rests on proved laws only.

    @param anchor The anchor's name, e.g. `AnchorFTA`.
    @param arguments The anchor's argument names in signature order (`anchor_arguments`).
    @param operators The declared commutative operators, anchor argument names.
    @return One law per operator, in the order of `operators`.
    @invariant An operator that is no argument of the anchor, or is declared twice, asserts.
    """
    assert len(set(operators)) == len(operators), f"an operator is declared twice: {operators}"
    count = len(arguments)
    numbers = ",".join(str(i) for i in range(1, count + 1))
    a, b, c = count + 1, count + 2, count + 3
    laws = []
    for name in operators:
        assert name in arguments, f"{name} is not an argument of {anchor} ({', '.join(arguments)})"
        op = arguments.index(name) + 1
        laws.append(f"(>[{numbers}]({anchor}[{numbers}])"
                    f"(>[{a},{b},{c}](in3[{a},{b},{c},{op}])(in3[{b},{a},{c},{op}])))")
    return laws


def laws_of_config(config):
    """
    @brief The laws of a loaded batch config's declared commutative operators.

    @details
    Reads the conjecturer parameter `commutative_operators` and the anchor's
    signature from a batch config (`configuration_reader`) and returns the
    laws `commutative_laws` builds; the compile wrote the same rows into the
    batch's supplied conjectures. A batch that declares no operator has no law.

    @param config A loaded batch config (`configuration_reader`).
    @return The laws, in declaration order; empty when none is declared.
    """
    operators = config.parameters.commutative_operators
    if not operators:
        return []
    anchor = config.anchor_name
    return commutative_laws(anchor, anchor_arguments(config[anchor].short_mpl_raw), operators)


def assert_laws_proved(tag, laws, theorems_path, compressed_out_paths):
    """
    @brief Assert that a batch proved every law its conjecturer relied on.

    @details
    The conjecturer folds the spellings that differ only by swapped inputs of
    a declared commutative operator before anything is proved; the batch
    must then prove the declared law itself, or an earlier batch of its
    theorems folder did (D-735). Reads the pool after the batch
    (`theorems.txt`, one proved theorem per line, as the prover saves it) and
    the lists of the proved theorems the compressor removed from that pool
    as derivable from the kept ones (`compressed_out_theorems.txt` of the
    batch and of every earlier batch of the folder that removed any), and
    asserts that each law is a line of one of them. A missing law stops the
    run: the fold assumed a statement no batch established.

    @param tag The batch, for the message.
    @param laws The batch's laws (`commutative_laws`).
    @param theorems_path The pool after the batch, `theorems.txt` of its theorems folder.
    @param compressed_out_paths The `compressed_out_theorems.txt` lists of the batch and its precursors that exist.
    @return None.
    @invariant A law in none of the files asserts; every file named must exist.
    """
    path = Path(theorems_path)
    assert path.is_file(), f"{tag}: no theorems file {path} to check the commutative laws in"
    proved = {line.strip() for line in path.read_text(encoding="utf-8").splitlines()}
    for out_path in map(Path, compressed_out_paths):
        assert out_path.is_file(), f"{tag}: no compressed-out file {out_path} to check the commutative laws in"
        proved |= {line.strip() for line in out_path.read_text(encoding="utf-8").splitlines()}
    for law in laws:
        assert law in proved, (f"{tag}: the conjecturer folded spellings by a commutative law the batch did not "
                               f"prove: {law}")
