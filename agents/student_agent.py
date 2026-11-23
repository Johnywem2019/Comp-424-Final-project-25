"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, get_top)
from constants import *
import numpy as np
import time





def after(board, reserves, player, move):
    """Return the position after `player` plays `move`. The original arrays are not changed.

    Takes:   board, reserves - the position before the move.
             player          - the player who moves, 1 or 2.
             move            - a legal Move for that player.
    Returns: (board, reserves), new arrays with the move played.
    Example: b2, r2 = after(board, reserves, 1, Move(None, (0, 0), LARGE))
    """
    b, r = copy_state(board, reserves)
    execute_move(b, r, player, move)
    return b, r



@register_agent("student_agent")        # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        # self.priority_squares = [[1, 1], [2, 1], [1, 2], [2,2],
        #                          [0,0],[0,1],[0,2],[0,3],
        #                          [3, 0], [3, 1], [3, 2], [3, 3],
        #                          [1, 0], [2,0], [1,3], [2,3]
        #                          ]
        self.obstacle_index=-1
        self.tile_vals = np.zeros((BOARD_SIZE, BOARD_SIZE))
        # TODO: change diagonals to be dependent on BOARD_SIZE
        self.diagonals = [[[0,0], [1,1], [2,2], [3,3]],
                          [[3,0], [2,1], [1, 2], [0, 3]]]
        coords = np.indices((BOARD_SIZE, BOARD_SIZE)).transpose(1, 2, 0)
        self.winning_lines = np.concatenate((coords, coords.swapaxes(0, 1)))
        self.fully_initialized = False



    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
        if not self.fully_initialized:
            self.calculate_tile_values(board)

        self.alpha_beta(board,reserves, player, opponent, -1000, 1000, 0, True)
        return random_move(board, reserves, player)

    def calculate_tile_values(self, board):
        for r in range(0,BOARD_SIZE):
            for c in range(0,BOARD_SIZE):
                if board[r, c][0] == OBSTACLE:
                    self.obstacle_index=[r,c]
                    self.tile_vals[r, c] = -1
                elif [r,c] in self.diagonals:
                    self.tile_vals[r, c] = 3
                else:
                    self.tile_vals[r, c] = 2
        self.tile_vals[self.obstacle_index[0], :] -= 1
        self.tile_vals[:, self.obstacle_index] -=1
        for i in range(0,1):
            if self.obstacle_index in self.diagonals[i]:
                self.tile_vals[self.diagonals[i]] -= 1
                self.winning_lines = np.append(self.winning_lines, self.diagonals[i-1]) # Add the
                # diagonal to the winning lines array
        self.winning_lines = np.delete(self.winning_lines, self.obstacle_index[0], axis=0)
        self.winning_lines = np.delete(self.winning_lines, self.obstacle_index[1]+BOARD_SIZE-1, axis=0)
        self.fully_initialized = True

    def board_eval(self, board, reserves, player, opponent):
        factors ={ #weights set arbitrarily
            "proximity_to_mate": {
                "score": 0,
                "weight": 500,
                "max": self.winning_lines.shape[0]
            },
            "op_pieces_captured": {
                "score": 0,
                "weight": 200,
                "max": sum(INITIAL_RESERVE) - INITIAL_RESERVE[-1]
            },
            "positional_score": {
                "score": 0,
                "weight": 300,
                "max": sum(INITIAL_RESERVE) - PIECES_REMOVED
            },
        }
        winning_score = sum(factor["weight"] for factor in factors.values())
        total_score = 0
        # checking for mate in 1 or 2:
        moves = get_valid_moves(board, reserves, player)
        safe=[]
        for mv in moves:
            b, r = after(board, reserves, player, mv)
            w = check_winner(b, player)
            if w == player:
                return winning_score# a winning move from this state
            if w == opponent:
                continue  # a losing move from this state
            opponent_wins = any(check_winner(after(b, r, opponent, om)[0], opponent) == opponent
                                for om in get_valid_moves(b, r, opponent))
            if not opponent_wins:
                safe.append(mv)
        if not safe:
            return -1*winning_score
        # Checking winning lines
        top_owners, top_sz = top_view(board)
        for line in self.winning_lines:
            cells_won = 0
            for cell in line:
                r = cell[0]
                c = cell[1]
                if top_owners[r, c] == PLAYER_1:
                    cells_won +=1
                    factors["positional_score"]["score"] += self.tile_vals[r, c]
                    #Check for opp pieces captured
                    for i in range(SMALL, top_sz[r, c]):
                        if board[r, c][i] == PLAYER_2:
                            factors["op_pieces_captured"]["score"] +=1

            if cells_won >= 2:
                factors["proximity_to_mate"]["score"] +=1
        for factor in factors.values():
            total_score += factor["weight"]*(factor["score"]/factor["max"])
        return total_score

    def alpha_beta(self, board, reserves, player, opponent, alpha, beta, depth, players_turn):
        depth_limit = 2
        print(depth)
        if depth == depth_limit:
            return self.board_eval(board, reserves, player, opponent)
        moves = get_valid_moves(board, reserves, player)
        for move in moves:
            b, r = after(board, reserves, player, move)
            if players_turn:
                alpha = max(alpha, self.alpha_beta(b, r, player, opponent, alpha, beta,
                                              depth+1, False))
                if alpha >= beta: return beta
            else:
                beta = min(beta, self.alpha_beta(b, r, player, opponent, alpha, beta,
                                              depth+1, True))
                if alpha >= beta: return beta
        return alpha if players_turn else beta