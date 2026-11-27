import random
import sys
from agents.base_agent import BaseAgent
from minichess.chess.fastchess import Chess
from minichess.chess.fastchess_utils import piece_matrix_to_legal_moves

class Task2Agent(BaseAgent):
    def __init__(self, name="Task2Agent"):
        super().__init__(name)
        self.search_depth = 4
        self.piece_values = {0: 100, 1: 300, 2: 310, 3: 500, 4: 900, 5: 20000}
        
        pawn_piece_square_table = [
            [90, 90, 90, 90], [40, 40, 40, 40], [20, 20, 20, 20], [10, 10, 10, 10], [0, 0, 0, 0]
        ]
        knight_piece_square_table = [
            [-20, -10, -10, -20], [-10, 0, 0, -10], [-10, 10, 10, -10], [-10, 0, 0, -10], [-20, -10, -10, -20]
        ]
        bishop_piece_square_table = [
            [-10, -10, -10, -10], [-10, 10, 10, -10], [-10, 10, 10, -10], [-10, 0, 0, -10], [-10, -10, -10, -10]
        ]
        rook_piece_square_table = [
            [0, 0, 0, 0], [5, 10, 10, 5], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]
        ]
        queen_piece_square_table = [[r + b for r, b in zip(r_row, b_row)] for r_row, b_row in zip(rook_piece_square_table, bishop_piece_square_table)]
        king_piece_square_table = [
            [-20, -30, -30, -20], [-20, -30, -30, -20], [-10, -20, -20, -10], [10, 10, 10, 10], [20, 30, 30, 20]
        ]
        
        self.piece_square_table = {
            1: {0: pawn_piece_square_table, 1: knight_piece_square_table, 2: bishop_piece_square_table, 3: rook_piece_square_table, 4: queen_piece_square_table, 5: king_piece_square_table},
            0: {0: pawn_piece_square_table[::-1], 1: knight_piece_square_table[::-1], 2: bishop_piece_square_table[::-1], 3: rook_piece_square_table[::-1], 4: queen_piece_square_table[::-1], 5: king_piece_square_table[::-1]}
        }

    def evaluate_board(self, chess_obj: Chess):
        game_result = chess_obj.game_result()
        if game_result is not None:
            if game_result == 1: return float('inf')
            if game_result == -1: return float('-inf')
            return 0

        score = 0
        for r in range(5):
            for c in range(4):
                piece = chess_obj.any_piece_at(r, c)
                if piece and piece[0] != -1:
                    piece_type, color = piece
                    value = self.piece_values[piece_type] + self.piece_square_table[color][piece_type][r][c]
                    score += value if color == 1 else -value
        return score

    def order_moves(self, chess_obj: Chess, moves: list):
        """Order moves to prioritize captures and promotions."""
        scored_moves = []
        for move in moves:
            score = 0
            (i, j), (dx, dy), promotion = move
            target_pos = (i + dx, j + dy)
            
            if promotion != -1:
                score += 1000
            
            captured_piece = chess_obj.any_piece_at(target_pos[0], target_pos[1])
            if captured_piece and captured_piece[0] != -1:
                score += self.piece_values[captured_piece[0]]
            
            scored_moves.append((score, move))
        
        scored_moves.sort(key=lambda item: item[0], reverse=True)
        # print(scored_moves, file=sys.stderr)
        # print([move for score, move in scored_moves], file=sys.stderr)
        # print(" ", file=sys.stderr)
        return [move for score, move in scored_moves]

    def alphabeta(self, chess_obj: Chess, depth: int, alpha: float, beta: float, is_maximizing: bool):
        if depth == 0 or chess_obj.game_result() is not None:
            return self.evaluate_board(chess_obj)

        piece_matrix, promotion_matrix = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(piece_matrix, promotion_matrix)
        
        if not legal_moves:
            return self.evaluate_board(chess_obj)
        
        sorted_moves = self.order_moves(chess_obj, legal_moves)

        if is_maximizing:
            value = float('-inf')
            for move in sorted_moves:
                (i, j), (dx, dy), promotion = move
                child_board = chess_obj.copy()
                child_board.make_move(i, j, dx, dy, promotion)
                value = max(value, self.alphabeta(child_board, depth - 1, alpha, beta, False))
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
            return value
        else:
            value = float('inf')
            for move in sorted_moves:
                (i, j), (dx, dy), promotion = move
                child_board = chess_obj.copy()
                child_board.make_move(i, j, dx, dy, promotion)
                value = min(value, self.alphabeta(child_board, depth - 1, alpha, beta, True))
                beta = min(beta, value)
                if beta <= alpha:
                    break
            return value

    def move(self, chess_obj: Chess):
        is_white_turn = chess_obj.turn == 1
        
        piece_matrix, promotion_matrix = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(piece_matrix, promotion_matrix)
        
        if not legal_moves:
            return None
        
        sorted_moves = self.order_moves(chess_obj, legal_moves)
        best_move = sorted_moves[0]
        
        alpha, beta = float('-inf'), float('inf')
        
        if is_white_turn:
            max_eval = float('-inf')
            for move in sorted_moves:
                (i, j), (dx, dy), promotion = move
                child_board = chess_obj.copy()
                child_board.make_move(i, j, dx, dy, promotion)
                eval_score = self.alphabeta(child_board, self.search_depth - 1, alpha, beta, False)
                if eval_score > max_eval:
                    max_eval = eval_score
                    best_move = move
                alpha = max(alpha, eval_score)
        else:
            min_eval = float('inf')
            for move in sorted_moves:
                (i, j), (dx, dy), promotion = move
                child_board = chess_obj.copy()
                child_board.make_move(i, j, dx, dy, promotion)
                eval_score = self.alphabeta(child_board, self.search_depth - 1, alpha, beta, True)
                if eval_score < min_eval:
                    min_eval = eval_score
                    best_move = move
                beta = min(beta, eval_score)
        
        return best_move

    def reset(self):
        pass