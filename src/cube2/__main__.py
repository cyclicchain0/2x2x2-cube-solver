"""Command line: python -m cube2 solve "R U F' U2"  |  python -m cube2 bfs"""

import argparse

from .bfs import BFSSolver
from .cube import apply_moves, net, parse_algorithm, solved_state


def main() -> None:
    p = argparse.ArgumentParser(prog="cube2")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("solve", help="optimal solution for a scramble")
    s.add_argument("scramble", help="moves in standard notation, e.g. \"R U F' U2\"")
    sub.add_parser("bfs", help="run the full BFS and print states per depth")
    args = p.parse_args()

    solver = BFSSolver()
    if args.cmd == "bfs":
        print(f"BFS over {solver.dist.size:,} states in {solver.seconds:.2f} s")
        for depth, count in enumerate(solver.layers):
            print(f"{depth:>3}  {count:>10,}")
    else:
        state = apply_moves(solved_state(), parse_algorithm(args.scramble))
        print(net(state), end="\n\n")
        moves = solver.solve(state)
        print(f"{len(moves)} moves: {' '.join(moves) or '(already solved)'}")


if __name__ == "__main__":
    main()
