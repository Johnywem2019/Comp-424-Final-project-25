"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time
# repository link https://github.com/Johnywem2019/Comp-424-Final-project-25/blob/main/agents/student_agent.py
@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.time_budget = 1.9
        self.win_score = 100000
        self.debug = False                # If True: self-checks and depth prints (slower)
        self.tt = {}                     # lives for this game only
        self.calls = 0                   # number of step() calls (for debug prints)

        all_lines = []
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if c + WIN_LENGTH <= BOARD_SIZE:
                    all_lines.append(tuple((r, c + k) for k in range(WIN_LENGTH)))
                if r + WIN_LENGTH <= BOARD_SIZE:
                    all_lines.append(tuple((r + k, c) for k in range(WIN_LENGTH)))
                if r + WIN_LENGTH <= BOARD_SIZE and c + WIN_LENGTH <= BOARD_SIZE:
                    all_lines.append(tuple((r + k, c + k) for k in range(WIN_LENGTH)))
                if r + WIN_LENGTH <= BOARD_SIZE and c - WIN_LENGTH + 1 >= 0:
                    all_lines.append(tuple((r + k, c - k) for k in range(WIN_LENGTH)))
        self.all_lines = all_lines


    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
      
        start = time.perf_counter()
        INF = float("inf")
        n = BOARD_SIZE
        board_area = n * n                         # 16 in a 4x4 board
        RES = board_area * 3                       # reserves live at bd[RES + (p-1)*3 + size]

        self.calls += 1
        budget = self.time_budget
        deadline = start + budget

        if len(self.tt) > 300000:                  # bound of table's memory
            self.tt.clear()

        line_weight = (0, 1, 8, 60, 60)      # score of open line by num of own pieces on it
        size_weight = 0.5                    # bonus per piece size on top of cell
        double_bonus = 150.0                 # separate "3 in a line" threats
        large_weight, medium_weight = 3.0, 1.0
        history_weight = 0.02                      # weight of the history ordering; 0.0 turns it off
        moves_on = bool(ALLOW_MOVES)

        # load the position into plain Python state
        bd = bytearray(RES + 6)            # owner of every (cell, size) slot, then both reserves
        top_own = [0] * board_area                 # owner of each cell's top piece (3 = obstacle)
        top_sz = [-1] * board_area                 # size of each cell's top piece (-1 = empty)

        # sets cell's top owner and size (no scoring updates)
        def raw_top(i):                    # setup only: no counters involved
            b = i * 3
            if bd[b + 2]:
                top_own[i] = bd[b + 2]; top_sz[i] = 2
            elif bd[b + 1]:
                top_own[i] = bd[b + 1]; top_sz[i] = 1
            elif bd[b]:
                top_own[i] = bd[b]; top_sz[i] = 0
            else:
                top_own[i] = 0; top_sz[i] = -1

        cells = []          # playable cells (everything but obstacle)
        obstacle = []
        for r in range(n):
            for c in range(n):
                i = r * n + c
                if board[r, c, 0] == OBSTACLE:
                    obstacle.append(i)
                    bd[i * 3] = bd[i * 3 + 1] = bd[i * 3 + 2] = 3
                    top_own[i] = 3
                else:
                    cells.append(i)
                    for s in range(3):
                        bd[i * 3 + s] = int(board[r, c, s])
                    raw_top(i)
        for p in (1, 2):
            for s in range(3):
                bd[RES + (p - 1) * 3 + s] = int(reserves[p, s])

        # one-time setup for this game
        if not hasattr(self, "live"):     # live = lines obstacle does not block
            self.live = [tuple(r * n + c for r, c in ln) for ln in self.all_lines
                         if not any((r * n + c) in obstacle for r, c in ln)]
            lo = [[] for _ in range(board_area)]    # lo[i] = ids of live lines through cell i
            tile_values = [0] * board_area          # how many live lines pass through each cell
            for lid, ln in enumerate(self.live):
                for i in ln:
                    lo[i].append(lid)
                    tile_values[i] += 1
            self.lines_of = lo
            self.tile_vals = tile_values
            self.tiles = tuple((i, tile_values[i]) for i in range(board_area) if tile_values[i])
        live, lines_of, tiles = self.live, self.lines_of, self.tiles
        NL = len(live)

        # contrib[mine][theirs] = a line's score from my point of view
        contributors = [[0.0] * 5 for _ in range(5)]
        for a in range(5):
            for b in range(5):
                if a and not b:
                    contributors[a][b] = float(line_weight[a])
                elif b and not a:
                    contributors[a][b] = -float(line_weight[b])

        # incremental counters, built once per call
        count_player = [0] * NL                      # top pieces of player 1 on each line
        count_opponent = [0] * NL
        count = (None, count_player , count_opponent)
        for lid, ln in enumerate(live):
            for i in ln:
                if top_own[i] == 1:
                    count_player [lid] += 1
                elif top_own[i] == 2:
                    count_opponent[lid] += 1
        line_score_sum = 0.0                          # sum of line scores
        player_3lines = opponent_3lines = 0                      # lines where I / the opponent have exactly three, unopposed
        tile_score = 0.0                          # square-value score
        for lid in range(NL):
            line_score_sum += contributors[count[player][lid]][count[opponent][lid]]
            if count[player][lid] == 3 and count[opponent][lid] == 0:
                player_3lines += 1
            if count[opponent][lid] == 3 and count[player][lid] == 0:
                opponent_3lines += 1
        for i, val in tiles:
            if top_own[i] == player:
                tile_score += val + size_weight * top_sz[i]
            elif top_own[i] == opponent:
                tile_score -= val + size_weight * top_sz[i]
                
        base_state = (line_score_sum, player_3lines, opponent_3lines, tile_score, tuple(count_player), tuple(count_opponent))
        move_cache = {}                    # best move per position, this call only
        hist = {}                          # history of cutoff moves, this call only
        check = [0]
        nodes = [0]
        suffix = (None, bytes((1, player)), bytes((2, player)))   # key suffix: mover and my seat

       
        def set_top(i, player1, player2):
            """changes cell's top piece and updates the square score, the line counters, the line score and the "three in a line" counts
            for the lines through that cell.
            (player1 = the new top owner, player2 = the new top size; -1 / 0 mean the cell is now empty.)"""

            nonlocal line_score_sum, player_3lines, opponent_3lines, tile_score
            top_owner = top_own[i]
            tile_val = self.tile_vals[i]
            if tile_val:                                    # square-value part
                if top_owner == player:
                    tile_score -= tile_val + size_weight * top_sz[i]
                elif top_owner == opponent:
                    tile_score += tile_val + size_weight * top_sz[i]
                if player1 == player:
                    tile_score += tile_val + size_weight * player2
                elif player1 == opponent:
                    tile_score -= tile_val + size_weight * player2
            if top_owner != player1:                               # line part: only if the owner changed
                for line in lines_of[i]:
                    a = count[player][line]
                    b = count[opponent][line]
                    line_score_sum -= contributors[a][b]
                    if a == 3 and b == 0:
                        player_3lines -= 1
                    elif b == 3 and a == 0:
                        opponent_3lines -= 1
                    if top_owner == player:
                        a -= 1; count[player][line] = a
                    elif top_owner == opponent:
                        b -= 1; count[opponent][line] = b
                    if player1 == player:
                        a += 1; count[player][line] = a
                    elif player1 == opponent:
                        b += 1; count[opponent][line] = b
                    line_score_sum += contributors[a][b]
                    if a == 3 and b == 0:
                        player_3lines += 1
                    elif b == 3 and a == 0:
                        opponent_3lines += 1
            top_own[i] = player1
            top_sz[i] = player2

        # works out a cell's new top piece and calls set_top()
        def top_of(i):
            b = i * 3
            if bd[b + 2]:
                set_top(i, bd[b + 2], 2)
            elif bd[b + 1]:
                set_top(i, bd[b + 1], 1)
            elif bd[b]:
                set_top(i, bd[b], 0)
            else:
                set_top(i, 0, -1)

        # play a move on bd[]
        def make(player1, src, dest, player2):
            if src < 0:
                bd[RES + (player1 - 1) * 3 + player2] -= 1      # piece leaves the reserve
            else:
                bd[src * 3 + player2] = 0           # piece leaves its cell
                top_of(src)                         # piece below shows again
            bd[dest * 3 + player2] = player1
            set_top(dest, player1, player2)

        # undo a move on bd
        def unmake(player1, src, dest, player2):
            bd[dest * 3 + player2] = 0
            top_of(dest)
            if src < 0:
                bd[RES + (player1 - 1) * 3 + player2] += 1
            else:
                bd[src * 3 + player2] = player1
                top_of(src)


        def winner(mover, src, dest):
            """Winner right after m moved. The opponent's line is checked first (uncovering rule).
            A line is done when one player has L top pieces on it.
            Only lines through the touched cells (src, dest) can have changed."""
            opp = 3 - mover
            co_, cm_ = count[opp], count[mover]
            if src >= 0:        # lifting may uncover an opponent line
                for line in lines_of[src]:
                    if co_[line] == WIN_LENGTH:
                        return opp
            for line in lines_of[dest]:
                if co_[line] == WIN_LENGTH:
                    return opp
            for line in lines_of[dest]:
                if cm_[line] == WIN_LENGTH:
                    return mover
            if src >= 0:
                for line in lines_of[src]:
                    if cm_[line] == WIN_LENGTH:
                        return mover
            return 0


        def evaluate():
            """Score from my point of view: the running counters plus the reserve terms."""
            score = line_score_sum + tile_score
            if player_3lines >= 2:
                score += double_bonus
            if opponent_3lines >= 2:
                score -= double_bonus
            mb, ob = RES + (player - 1) * 3, RES + (opponent - 1) * 3       # start of each player's reserve bytes
            return score + large_weight * (bd[mb + 2] - bd[ob + 2]) + medium_weight * (bd[mb + 1] - bd[ob + 1])


        def evaluate_slow():
            """The full-scan evaluation, used only to check the incremental one (debug)."""
            score = 0.0
            player_3s = opponent_3s = 0
            for ln in live:
                plyr = opp = 0
                for cell in ln:
                    owner = top_own[cell]
                    if owner == player:
                        plyr += 1
                    elif owner == opponent:
                        opp += 1
                if plyr and not opp:
                    score += line_weight[plyr]
                    if plyr == 3:
                        player_3s += 1
                elif opp and not plyr:
                    score -= line_weight[opp]
                    if opp == 3:
                        opponent_3s += 1
            if player_3s >= 2:
                score += double_bonus
            if opponent_3s >= 2:
                score -= double_bonus
            for cell, tile_val in tiles:
                owner = top_own[cell]
                if owner == player:
                    score += tile_val + size_weight * top_sz[cell]
                elif owner == opponent:
                    score -= tile_val + size_weight * top_sz[cell]
            mb, ob = RES + (player - 1) * 3, RES + (opponent - 1) * 3
            return score + large_weight * (bd[mb + 2] - bd[ob + 2]) + medium_weight * (bd[mb + 1] - bd[ob + 1])


        # generates placements from reserve and moves of the mover's pieces
        def gen(mover):
            base = RES + (mover - 1) * 3
            out = []
            for size in (0, 1, 2):        # checking 3 sizes of pieces (in reserves)
                if bd[base + size] > 0:     # piece fits on cell whose top piece is smaller
                    out += [(-1, d, size) for d in cells if top_sz[d] < size]
            if moves_on:
                for i in cells:
                    if top_own[i] == mover:     # only top pieces can be lifted
                        size = top_sz[i]
                        out += [(i, d, size) for d in cells if d != i and top_sz[d] < size]
            return out

        # quickly checks that best move is still legal
        def legal(mover, mv):
            src, dest, size = mv
            if not (0 <= dest < board_area) or top_own[dest] == 3 or top_sz[dest] >= size:
                return False
            if src < 0:
                return bd[RES + (mover - 1) * 3 + size] > 0
            return (src != dest and 0 <= src < board_area and top_own[src] == mover
                    and top_sz[src] == size)


        def cheap_key(mover, mv):
            """Move-ordering score from line counts, plus a small history bonus.
            Rewards cell value, covering opp's pieces, building open lines and 
            blocking opp's growing lines.
            """
            dest, size = mv[1], mv[2]
            score = self.tile_vals[dest] + 0.3 * size
            if top_own[dest] == 3 - mover:
                score += 2 + size                      # covering an opponent piece
            for line in lines_of[dest]:
                plyrs = count[mover][line]
                opps = count[3 - mover][line]
                if not opps:
                    score += plyrs                   # builds one of my open lines
                elif not plyrs and opps >= 2:
                    score += 4 * opps             # sits on an opponent's growing line
            if history_weight:
                history_multiplier = hist.get(mv)
                if history_multiplier:
                    score += history_weight * (history_multiplier if history_multiplier < 400 else 400)
            return score

        # search
        def get_first_children(mover):
            """Root only: [(sort_key, term, move, static)] best for mover first.
            Finds immediate wins and losses, scores other moves and sorts them
            """
            out = []
            sign = 1 if mover == player else -1
            for move in gen(mover):
                if pc() > deadline:
                    raise TimeoutError
                src, dest, size = move
                make(mover, src, dest, size)
                w = winner(mover, src, dest)
                if w == player:
                    term, k, stat = 1, 1e9, 0.0
                elif w == opponent:
                    term, k, stat = -1, -1e9, 0.0
                else:
                    stat = evaluate()
                    term, k = None, stat
                unmake(mover, src, dest, size)
                out.append((sign * k, term, move, stat))
            out.sort(key=lambda x: x[0], reverse=True)
            return out

        def child_value(mover, mv, depth, alpha, beta):
            """ plays a move, return win or loss value if game ends.
            Otherwise, recurses into ab, then undoes the move.            
            """
            src, dest, size = mv
            make(mover, src, dest, size)
            w = winner(mover, src, dest)
            if w == player:
                val = self.win_score + depth        # win (larger depth left = faster win = higher score)
            elif w == opponent:
                val = -(self.win_score + depth)     # lose
            else:
                val = ab(3 - mover, depth - 1, alpha, beta)   # recurse into ab
            unmake(mover, src, dest, size)   # undo the move
            return val

        # alpha-beta search (minimax where we maximize and opponent minimizes)
        def ab(mover, depth, alpha, beta):
            if pc() > deadline:                        # one clock check per node
                raise TimeoutError
            nodes[0] += 1
            key = bytes(bd) + suffix[mover]
            entry = self.tt.get(key)                   # transposition table lookup
            # entry = (depth, flag, value, best_move); flag 0 = exact, 1 = lower bound, 2 = upper bound
            if entry is not None and entry[0] >= depth:
                flag, value = entry[1], entry[2]
                if flag == 0:
                    return value
                if flag == 1:
                    if value > alpha:
                        alpha = value
                else:
                    if value < beta:
                        beta = value
                if alpha >= beta:
                    return value
            a_in, b_in = alpha, beta       # original window to classify result below
            maximizing = (mover == player)
            best = -INF if maximizing else INF
            best_mv = None

            if depth <= 1:                             # last ply
                # eval each child statically, no further recursion
                any_move = False
                for move in gen(mover):
                    any_move = True
                    src, dest, size = move
                    make(mover, src, dest, size)
                    w = winner(mover, src, dest)
                    if w == player:
                        val = self.win_score + 1
                    elif w == opponent:
                        val = -(self.win_score + 1)
                    else:
                        val = evaluate()
                    unmake(mover, src, dest, size)      # undo move
                    if maximizing:
                        if val > best:
                            best = val
                        if best > alpha:
                            alpha = best
                    else:
                        if val < best:
                            best = val
                        if best < beta:
                            beta = best
                    if alpha >= beta:
                        break               # pruning
                if not any_move:            # no legal move = the mover loses
                    return -self.win_score if maximizing else self.win_score
            else:
                # best move from cache or TT is tried first
                pref = move_cache.get(key)
                if pref is None and entry is not None and len(entry) > 3:
                    pref = entry[3]
                tried = None
                if pref is not None and legal(mover, pref):
                    tried = pref                       # stage 1: no move generation
                    best = child_value(mover, pref, depth, alpha, beta)
                    best_mv = pref
                    if maximizing:
                        if best > alpha:
                            alpha = best
                    elif best < beta:
                        beta = best
                    if alpha >= beta:
                        hist[pref] = hist.get(pref, 0) + depth * depth     # remember cutoff moves
                if alpha < beta:                       # stage 2: only if no cutoff yet
                    moves = gen(mover)
                    if tried is not None:
                        moves = [m for m in moves if m != tried]
                    if not moves and tried is None:
                        return -self.win_score if maximizing else self.win_score
                    moves.sort(key=lambda m: cheap_key(mover, m), reverse=True)
                    for move in moves:
                        val = child_value(mover, move, depth, alpha, beta)
                        if maximizing:
                            if val > best:
                                best, best_mv = val, move
                            if best > alpha:
                                alpha = best
                        else:
                            if val < best:
                                best, best_mv = val, move
                            if best < beta:
                                beta = best
                        if alpha >= beta:
                            hist[move] = hist.get(move, 0) + depth * depth
                            break       # pruning
            # classify the result for the TT
            if best <= a_in:
                flag = 2
            elif best >= b_in:
                flag = 1
            else:
                flag = 0
            self.tt[key] = (depth, flag, best, best_mv)     # only reached by finished searches
            if best_mv is not None:
                move_cache[key] = best_mv
            return best

        # OUTPUT
        # converts internal tuple to a Move (helpers.py class)
        def to_move(mv):
            src, dest, size = mv
            d = (dest // n, dest % n)
            if src < 0:
                return Move(None, d, size)
            return Move((src // n, src % n), d, size)


        def finish(mv):
            """Return a verified legal Move; fall back to random if anything is off."""
            try:
                m = to_move(mv)
                if m in get_valid_moves(board, reserves, player):
                    return m
            except Exception:
                pass
            return random_move(board, reserves, player)

        # root: iterative deepening
        # Search depth 1, 2, 3, ... until time runs out; keep the best move of the last finished depth.
        best_mv = None
        depth_best = None
        try:
            children = get_first_children(player)  # all our moves, with immediate wins/losses flagged
            if not children:
                return random_move(board, reserves, player)

            snapshot = bytes(bd)    # check that make/unmake leave bd unchanged


            if children[0][1] == 1:                        # immediate win
                return finish(children[0][2])
            children = [k for k in children if k[1] != -1] or children   # avoid moves that lose at once
            best_mv = children[0][2]
            if len(children) == 1:      # only one sensible, no need to search
                return finish(best_mv)
            order = [(k[2], k[1], k[3]) for k in children]


            for depth in range(1, 40):
                depth_best, depth_val = None, -INF
                alpha = -INF
                for move, term, stat in order:
                    if pc() > deadline:
                        raise TimeoutError
                    if term is not None:
                        val = term * (self.win_score + depth)   # known immediate win/loss
                    elif depth <= 1:
                        val = stat      # depth 1: static score only
                    else:
                        src, dest, size = move
                        make(player, src, dest, size)
                        val = ab(opponent, depth - 1, alpha, INF)
                        unmake(player, src, dest, size)
                    if val > depth_val:
                        depth_best, depth_val = move, val
                    if depth_val > alpha:
                        alpha = depth_val
                best_mv = depth_best                   # this depth finished completely
                depth_best = None
                order.sort(key=lambda x: x[0] != best_mv)
                if depth_val >= self.win_score or depth_val <= -self.win_score:
                    break
        except TimeoutError:
            if depth_best is not None:                 # best move found so far in the unfinished depth
                best_mv = depth_best
        except Exception:
            return random_move(board, reserves, player)
        return finish(best_mv) if best_mv is not None else random_move(board, reserves, player)
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
