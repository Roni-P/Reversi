# Written by Roni Pivnik, roni12332128@gmail.com, 14.12.2025
# -------------------------------------
# Imports
# -------------------------------------
import argparse
from copy import deepcopy
from math import inf
from typing import List, Tuple


"""
Reversi.py - Reversi game simulator with heuristic and minimax play.

The program implements the game of Reversi on a generic NxN board (default 8x8),
together with:

    - A generic game representation:
        * State: board, player to move, and move index.
        * Actions: legal placements that flip at least one opponent disc.
        * Transition model: applying an action and flipping all captured discs.
        * Terminal test: full board or no legal moves for either player.
        * Utility: disc-count difference at terminal states.

    - A text-based display of states and transitions, in the format required
      by the assignment (State number, board, and disc counts).

    - A simple "methodical" policy that always chooses the first legal action
      in a fixed systematic order (row-major order over the board).

    - A heuristic evaluation function combining:
        * Disc difference
        * Mobility (number of legal moves)
        * Corner control
      with fixed weights.

    - Search-based decision policies:
        1) One-step greedy heuristic:
           On each turn, choose the move whose resulting state has the
           highest heuristic value.

        2) Depth-2 minimax with heuristic:
           On each turn, build a depth-2 game tree (current move +
           opponent's reply), evaluate leaves using the heuristic, and
           back up minimax values.

Command-line interfaces:

    - Reversi.py --displayAllActions num
        Find a reachable state with at least 'num' discs on the board, and
        display all legal actions from that state and their resulting boards.

    - Reversi.py --methodical n
        Play a full game using the "first legal move" policy, display the
        first 'n' transitions, and the final terminal state.

    - Reversi.py H
        Play a full game where both players use the one-step greedy heuristic
        policy, and display the final state.

    - Reversi.py H --ahead 2
        Play a full game where both players use depth-2 minimax with the same
        heuristic evaluation function, and display the final state.
"""


EMPTY = '-'
PLAYER1 = 'x'
PLAYER2 = 'o'

DIRECTIONS = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),          (0, 1),
    (1, -1),  (1, 0), (1, 1),
]

def opponent(player: str) -> str:
    """
    Return the opponent of the given player.

    :param player: Current player ('x' or 'o').
    :return: 'x' if player is 'o', and 'o' if player is 'x'.
    """
    if player == PLAYER2:
        return PLAYER1
    else:
        return PLAYER2

# -------------------------------------
# The State
# -------------------------------------

class State:
    """
    Represents a single Reversi game state.

    State representation:
        - board: 2D list of strings of size NxN (default 8x8).
        Each cell is one of:
            '-' : empty
            'x' : disc of Player 1
            'o' : disc of Player 2
        - player: string indicating which player is to move in this state:
        'x' for Player 1, 'o' for Player 2.
        - move_index: integer indicating the chronological index of the state
        from the beginning of the game (initial state is 0, each applied
        move increments the index by 1).

    The State object is a light container that holds the current configuration
    of the board, whose turn it is, and how many moves have been played so far.
    All game logic (actions, transitions, terminal test, etc.) is implemented
    in the Reversi class.
    """
    def __init__(self, board: List[List[str]], player: str, move_index: int):
        """
        Represent a single game state.

        :param board: 2D list representing the board, with '-', 'x', 'o'.
        :param player: Player to move in this state ('x' or 'o').
        :param move_index: Sequential index of this state from the beginning of the game.
        """
        self.board = board
        self.player = player  # 'x' or 'o'
        self.move_index = move_index


# -------------------------------------
# The Game
# -------------------------------------

class Reversi:
    """
    Represents the Reversi (Othello) game and all state-space search components.

    Features:
        - States: board configuration, current player ('x' or 'o'), and move index.
        - Actions: all legal placements that flip at least one opponent disc.
          Actions are ordered systematically (row-major over the board).
        - Transition model: places a disc, flips captured discs, switches player,
          and increments move_index.
        - Terminal test: board full, or both players have no legal moves.
        - Utility: disc difference for a given player.

    Additional functionality:
        - Display: printing states and transitions in assignment-required format.
        - Heuristic evaluation: weighted combination of disc difference, mobility,
          and corner control.
        - Search policies:
            * Methodical play (first legal move),
            * Greedy heuristic (1-ply),
            * Minimax depth-2 (no pruning) using the same heuristic.
    """

    def __init__(self, initial_state: State):
        """
        Initialize a Reversi game with a given initial state.

        :param initial_state: The starting State of the game.
        """
        self.initial_state = initial_state

    def to_move(self, state: State) -> str:
        """
        Return the player whose turn it is in the given state.

        :param state: Current game state.
        :return: Player to move ('x' or 'o').
        """
        return state.player

    # helper
    def on_board(self, state: State, i: int, j: int) -> bool:
        """
        Check whether the given coordinates are on the board.

        :param state: Current game state.
        :param i: Row index.
        :param j: Column index.
        :return: True if (i, j) is within the board bounds, False otherwise.
        """
        return 0 <= i < len(state.board) and 0 <= j < len(state.board[0])

    # helper
    def flips_for_move(self, state: State, i: int, j: int,)\
            -> List[Tuple[int, int]]:
        """
        Compute the list of opponent discs that would be flipped
        if the current player plays at position (i, j).

        :param state: Current game state.
        :param i: Row index of the candidate move.
        :param j: Column index of the candidate move.
        :return: List of (row, col) positions to flip. Empty list if move is illegal.
        """
        if not self.on_board(state, i, j) or state.board[i][j] != EMPTY:
            return []

        to_flip = []

        for di, dj in DIRECTIONS:
            new_i, new_j = i + di, j + dj
            current_line = []

            # First step must be an opponent disc
            if (not self.on_board(state, new_i, new_j) or
                    state.board[new_i][new_j] != opponent(state.player)):
                continue

            # Move while we see opponent discs
            while (self.on_board(state, new_i, new_j) and
                   state.board[new_i][new_j] == opponent(state.player)):
                current_line.append((new_i, new_j))
                new_i += di
                new_j += dj

            # Went off board?
            if not self.on_board(state, new_i, new_j):
                continue

            # Valid direction only if we end on our own disc
            if state.board[new_i][new_j] == state.player and current_line:
                to_flip.extend(current_line)

        return to_flip


    def actions(self, state: State) -> List[Tuple[int, int]]:
        """
        Return the list of all legal moves for the current player in the state.

        :param state: Current game state.
        :return: List of (row, col) positions where a legal move exists.
        """
        moves = []
        # go through every cell on the board
        for i in range(len(state.board)):
            for j in range(len(state.board[i])):
                # check if there are flips for this move
                if self.flips_for_move(state, i, j):
                    moves.append((i, j))
        return moves


    def result(self, state: State, action: Tuple[int, int]) -> State:
        """
        Apply a legal action to a state and return the resulting new state.

        :param state: Current game state.
        :param action: Tuple (row, col) representing the move to apply.
        :return: New State after applying the move and flipping discs.
        :raises ValueError: If the given action is illegal in this state.
        """
        i, j = action
        board_copy = deepcopy(state.board)
        player = state.player

        to_flip = self.flips_for_move(state, i, j)
        if not to_flip:
            raise ValueError(f"Illegal move {action} for player {player}")

        # Place the disc
        board_copy[i][j] = player
        # Flip all captured discs
        for r, c in to_flip:
            board_copy[r][c] = player

        # Next player's turn, increment move index
        return State(board_copy, opponent(player), state.move_index + 1)


    def is_terminal(self, state: State) -> bool:
        """
        Check whether the given state is a terminal state of the game.

        A state is terminal if:
        - The board is full, or
        - Neither the current player nor the opponent has any legal moves.

        :param state: Current game state.
        :return: True if the game is over, False otherwise.
        """
        # Board full?
        full = True
        for i in range(len(state.board)):
            for j in range(len(state.board[i])):
                if state.board[i][j] == EMPTY:
                    full = False
                    break

        if full:
            return True

        # No moves for current player and no moves for opponent
        if not self.actions(state) and \
                not self.actions(State(deepcopy(state.board),
                                       opponent(state.player), state.move_index + 1)):
            return True

        return False

    # helper
    def count_discs(self, state: State) -> Tuple[int, int]:
        """
        Count how many discs each player has on the board.

        :param state: Current game state.
        :return: Tuple (p1_discs, p2_discs) with counts for PLAYER1 and PLAYER2.
        """
        p1 = 0
        for i in range(len(state.board)):
            for j in range(len(state.board[i])):
                if state.board[i][j] == PLAYER1:
                    p1 += 1

        p2 = 0
        for i in range(len(state.board)):
            for j in range(len(state.board[i])):
                if state.board[i][j] == PLAYER2:
                    p2 += 1

        return p1, p2

    # helper
    def total_discs(self, state: State) -> int:
        """
        Compute the total number of discs on the board.

        :param state: Current game state.
        :return: Total number of non-empty cells.
        """
        p1, p2 = self.count_discs(state)
        return p1 + p2

    def utility(self, state: State, player: str) -> int:
        """
        Compute the utility of a terminal state from the perspective of 'player',
        based on disc difference.

        :param state: Terminal game state.
        :param player: Player for whom to compute the utility ('x' or 'o').
        :return: disc_count(player) - disc_count(opponent(player)).
        """
        p1, p2 = self.count_discs(state)
        if player == PLAYER1:
            return p1 - p2
        else:
            return p2 - p1


    # printing helpers
    def display_state(self, state: State, show_result: bool = True) -> None:
        """
        Print a single state in the required text format.

        :param state: State to display.
        :param show_result: If True, also print disc counts and total.
        :return: None.
        """
        print(f"State {state.move_index}")
        for row in state.board:
            print(' '.join(row))

        if show_result:
            p1, p2 = self.count_discs(state)
            total = p1 + p2
            print(f"Result – Player 1: {p1} disks, Player 2: {p2} disks, Total: {total} disks")


    def display_transition(self, before: State, after: State,
                           action: Tuple[int, int]) -> None:
        """
        Print a transition between two states:
        - The source state (before the move),
        - The target state with information about the player and the action.

        :param before: Source state before the move.
        :param after: Resulting state after the move.
        :param action: The move applied, as (row, col).
        :return: None.
        """
        # Print source state
        self.display_state(before, show_result=False)

        # Which player moved?
        player_num = 3
        if before.player == PLAYER1:
            player_num = 1
        else:
            player_num = 2

        # Header for the move
        print(f"State {after.move_index}, Player {player_num} moved, Action {action}")

        # Board of new state
        for row in after.board:
            print(' '.join(row))

        # Result line for the new state
        p1, p2 = self.count_discs(after)
        total = p1 + p2
        print(f"Result – Player 1: {p1} disks, Player 2: {p2} disks, Total: {total} disks")

    # -------------------------------------
    # The Heuristic
    # -------------------------------------
    def heuristic(self, state: State, player: str) -> int:
        """
        Heuristic evaluation function for a given state and player.
        Combines disc difference, mobility, and corner control.

        :param state: Game state to evaluate.
        :param player: Player for whom to compute the heuristic ('x' or 'o').
        :return: Heuristic value (higher is better for 'player').
        """
        # disc difference
        p1, p2 = self.count_discs(state)
        if player == PLAYER1:
            disc_diff = p1 - p2
        else:
            disc_diff = p2 - p1

        # mobility difference
        # number of legal moves for player vs opponent on the same board
        board = state.board
        opp = opponent(player)

        player_moves = len(self.actions(State(board, player, state.move_index)))
        opp_moves = len(self.actions(State(board, opp, state.move_index)))
        mobility_diff = player_moves - opp_moves

        # corner control
        size = len(board)
        corners = [(0, 0), (0, size - 1), (size - 1, 0), (size - 1, size - 1)]
        player_corners = 0
        opp_corners = 0

        for (i, j) in corners:
            if board[i][j] == player:
                player_corners += 1
            elif board[i][j] == opp:
                opp_corners += 1

        corner_diff = player_corners - opp_corners

        # weighted sum
        w_disc = 1
        w_mob = 2
        w_corner = 5

        value = (w_disc * disc_diff +
                 w_mob * mobility_diff +
                 w_corner * corner_diff)

        return value


def initial_board(size: int = 8) -> List[List[str]]:
    """
    Create the standard initial Reversi board of the given size.

    :param size: Board dimension (size x size), default is 8.
    :return: 2D list representing the initial board.
    """
    board = []
    for i in range(size):
        row = []
        for j in range(size):
            row.append(EMPTY)
        board.append(row)

    mid = size // 2
    board[mid - 1][mid - 1] = PLAYER2
    board[mid][mid] = PLAYER2
    board[mid - 1][mid] = PLAYER1
    board[mid][mid - 1] = PLAYER1

    return board


def find_state_with_at_least_num_discs(game: Reversi, num: int) -> State:
    """
    Starting from the game's initial state, simulate using the methodical policy
    (always choose the first legal action) until a state with at least 'num'
    discs is reached.

    :param game: Reversi game object.
    :param num: Minimum number of discs required.
    :return: First reachable State containing at least 'num' discs.
    """
    state = game.initial_state

    while game.total_discs(state) < num and not game.is_terminal(state):
        moves = game.actions(state)
        if not moves:
            # Pass turn to opponent (no move, no new state number)
            state = State(deepcopy(state.board),
                          opponent(state.player),
                          state.move_index)
            # If opponent also has no moves, game is terminal
            if not game.actions(state):
                break
            continue

        # methodical: first legal action in row-major order
        first_move = moves[0]
        state = game.result(state, first_move)

    return state

def display_all_actions_from_state(game: Reversi, state: State) -> None:
    """
    Display all possible actions from the given state and the resulting states.

    :param game: Reversi game object.
    :param state: State from which to list and display all actions.
    :return: None.
    """
    # all possible actions from this state, in your systematic order
    moves = game.actions(state)

    for move in moves:
        new_state = game.result(state, move)
        game.display_transition(state, new_state, move)



def run_methodical_game(game: Reversi, n: int) -> None:
    """
    Run a full game where in each turn the first legal move in the systematic
    order is chosen. Display the first n transitions and the final state.

    :param game: Reversi game object.
    :param n: Number of moves to display before the final state.
    :return: None.
    """
    state = game.initial_state
    moves_applied = 0

    while not game.is_terminal(state):
        moves = game.actions(state)
        if not moves:
            # Pass turn
            state = State(deepcopy(state.board),
                          opponent(state.player),
                          state.move_index)
            # If opponent also has no moves, game ends
            if not game.actions(state):
                break
            continue

        move = moves[0]  # first in systematic order
        new_state = game.result(state, move)
        moves_applied += 1

        if moves_applied <= n:
            game.display_transition(state, new_state, move)

        state = new_state

    print("Final state:")
    game.display_state(state)  # includes result line now


def choose_best_action_greedy(game: Reversi, state: State) \
        -> Tuple[int, int] or None:
    """
    Choose the action that maximizes the heuristic value of the resulting state
    for the current player (1-step lookahead).

    :param game: Reversi game object.
    :param state: Current game state.
    :return: Best move (row, col) or None if there are no legal moves.
    """
    moves = game.actions(state)
    if not moves:
        return None

    current_player = state.player
    best_move = None
    best_value = None

    for move in moves:
        next_state = game.result(state, move)
        value = game.heuristic(next_state, current_player)

        if best_value is None or value > best_value:
            best_value = value
            best_move = move

    return best_move


def run_heuristic_game(game: Reversi) -> None:
    """
    Run a full game where both players use a 1-step greedy heuristic policy.

    :param game: Reversi game object.
    :return: None.
    """
    state = game.initial_state

    while not game.is_terminal(state):
        moves = game.actions(state)
        if not moves:
            # pass turn
            state = State(deepcopy(state.board),
                          opponent(state.player),
                          state.move_index)
            # if opponent also has no moves, game ends
            if not game.actions(state):
                break
            continue

        best_move = choose_best_action_greedy(game, state)
        if best_move is None:
            # should not happen, but just in case
            state = State(deepcopy(state.board),
                          opponent(state.player),
                          state.move_index)
            continue

        state = game.result(state, best_move)

    print("Final state (heuristic greedy):")
    game.display_state(state)  # includes result line

def minimax_value_depth(game: Reversi, state: State, depth: int,
                        root_player: str) -> int:
    """
    Compute the minimax value of a state up to a given depth, from the
    perspective of root_player, using the heuristic at leaf nodes.

    :param game: Reversi game object.
    :param state: Current game state.
    :param depth: Remaining depth (in plies) to search.
    :param root_player: Player whose point of view is used ('x' or 'o').
    :return: Minimax value estimated by the heuristic at depth 0 or terminal.
    """
    # base case
    if depth == 0 or game.is_terminal(state):
        return game.heuristic(state, root_player)

    moves = game.actions(state)

    # If no moves: pass turn
    if not moves:
        # create a passed-turn state (same board, other player)
        passed_state = State(deepcopy(state.board),
                             opponent(state.player),
                             state.move_index)
        # one ply consumed
        return minimax_value_depth(game, passed_state, depth - 1, root_player)

    # max-node if it's root_player's turn, min-node otherwise
    if state.player == root_player:
        value = -inf
        for move in moves:
            child = game.result(state, move)
            child_val = minimax_value_depth(game, child, depth - 1, root_player)
            if child_val > value:
                value = child_val
        return value
    else:
        value = inf
        for move in moves:
            child = game.result(state, move)
            child_val = minimax_value_depth(game, child, depth - 1, root_player)
            if child_val < value:
                value = child_val
        return value

def choose_best_action_minimax_depth2(game: Reversi, state: State) \
        -> Tuple[int, int] or None:
    """
    Choose the best action for the current player using a depth-2 minimax
    search with the given heuristic.

    :param game: Reversi game object.
    :param state: Current game state.
    :return: Best move (row, col) or None if there are no legal moves.
    """
    moves = game.actions(state)
    if not moves:
        return None

    root_player = state.player
    best_move = None
    best_value = None

    for move in moves:
        child = game.result(state, move)
        # we've already done one ply, so we pass depth=1 to look one more ply ahead
        value = minimax_value_depth(game, child, depth=1, root_player=root_player)

        if best_value is None or value > best_value:
            best_value = value
            best_move = move

    return best_move

def run_minimax_game_depth2(game: Reversi) -> None:
    """
    Run a full game where both players use depth-2 minimax with the same
    heuristic evaluation function.

    :param game: Reversi game object.
    :return: None.
    """
    state = game.initial_state

    while not game.is_terminal(state):
        moves = game.actions(state)
        if not moves:
            # pass turn
            state = State(deepcopy(state.board),
                          opponent(state.player),
                          state.move_index)
            if not game.actions(state):
                break
            continue

        best_move = choose_best_action_minimax_depth2(game, state)
        if best_move is None:
            # no legal moves: pass (defensive)
            state = State(deepcopy(state.board),
                          opponent(state.player),
                          state.move_index)
            continue

        state = game.result(state, best_move)

    print("Final state (minimax depth 2):")
    game.display_state(state)  # includes result line



def main():
    """
    Command line interface for running the Reversi simulations.

    Supported modes:
    - No positional mode: show initial state.
    - H: heuristic modes
        * Reversi.py H           - greedy 1-step heuristic
        * Reversi.py H --ahead 2 - minimax depth-2 with heuristic
    - --displayAllActions num    - show all actions from a state with >= num discs.
    - --methodical n             - methodical play, show first n moves and final state.

    :return: None.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs='?', help="H for heuristic mode")
    parser.add_argument("--displayAllActions", type=int, metavar="num",
                        help="Show all actions from a state with at least num discs.")
    parser.add_argument("--methodical", type=int, metavar="n",
                        help="Run methodical game and show first n states + final state.")
    parser.add_argument("--ahead", type=int, metavar="k",
                        help="Lookahead depth in heuristic mode (e.g., 2 for minimax).")
    args = parser.parse_args()

    initial_state = State(initial_board(), PLAYER1, 0)
    game = Reversi(initial_state)

    if args.mode == 'H':
        if args.ahead == 2:
            # Question 3: minimax depth 2
            run_minimax_game_depth2(game)
        else:
            # Question 2: greedy 1-step heuristic
            run_heuristic_game(game)

    elif args.displayAllActions is not None:
        num = args.displayAllActions
        s = find_state_with_at_least_num_discs(game, num)
        display_all_actions_from_state(game, s)

    elif args.methodical is not None:
        n = args.methodical
        run_methodical_game(game, n)

    else:
        game.display_state(game.initial_state)



if __name__ == '__main__':
    main()