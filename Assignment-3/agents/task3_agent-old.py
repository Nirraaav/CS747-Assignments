import random
from agents.base_agent import BaseAgent
from minichess.chess.fastchess import Chess
from minichess.chess.fastchess_utils import piece_matrix_to_legal_moves

class Task3Agent(BaseAgent):
    def __init__(self, name="Task3Agent"):
        super().__init__(name)
        self.search_depth = 4
        self.piece_values = {0: 100, 1: 300, 2: 310, 3: 500, 4: 900, 5: 20000}
        
        pawn_pst = [
            [90, 90, 90, 90], [40, 40, 40, 40], [20, 20, 20, 20],
            [10, 10, 10, 10], [0, 0, 0, 0]
        ]
        knight_pst = [
            [-20, -10, -10, -20], [-10, 0, 0, -10], [-10, 10, 10, -10],
            [-10, 0, 0, -10], [-20, -10, -10, -20]
        ]
        bishop_pst = [
            [-10, -10, -10, -10], [-10, 10, 10, -10], [-10, 10, 10, -10],
            [-10, 0, 0, -10], [-10, -10, -10, -10]
        ]
        rook_pst = [
            [0, 0, 0, 0], [5, 10, 10, 5], [0, 0, 0, 0],
            [0, 0, 0, 0], [0, 0, 0, 0]
        ]
        queen_pst = [[r + b for r, b in zip(r_row, b_row)] for r_row, b_row in zip(rook_pst, bishop_pst)]
        king_pst = [
            [-20, -30, -30, -20], [-20, -30, -30, -20], [-10, -20, -20, -10],
            [10, 10, 10, 10], [20, 30, 30, 20]
        ]
        
        self.pst = {
            1: {0: pawn_pst, 1: knight_pst, 2: bishop_pst, 3: rook_pst, 4: queen_pst, 5: king_pst},
            0: {0: pawn_pst[::-1], 1: knight_pst[::-1], 2: bishop_pst[::-1], 3: rook_pst[::-1], 4: queen_pst[::-1], 5: king_pst[::-1]}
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
                    value = self.piece_values[piece_type] + self.pst[color][piece_type][r][c]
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

# # import random
# # import time
# # from agents.base_agent import BaseAgent
# # from minichess.chess.fastchess import Chess
# # from minichess.chess.fastchess_utils import piece_matrix_to_legal_moves

# # class Task3Agent(BaseAgent):
# #     def __init__(self, name="Task3Agent"):
# #         super().__init__(name)
# #         self.max_search_depth = 5 # The *maximum* depth we'll try to reach
# #         self.piece_values = {0: 100, 1: 300, 2: 310, 3: 500, 4: 900, 5: 20000}
        
# #         pawn_pst = [
# #             [90, 90, 90, 90], [40, 40, 40, 40], [20, 20, 20, 20],
# #             [10, 10, 10, 10], [0, 0, 0, 0]
# #         ]
# #         knight_pst = [
# #             [-20, -10, -10, -20], [-10, 0, 0, -10], [-10, 10, 10, -10],
# #             [-10, 0, 0, -10], [-20, -10, -10, -20]
# #         ]
# #         bishop_pst = [
# #             [-10, -10, -10, -10], [-10, 10, 10, -10], [-10, 10, 10, -10],
# #             [-10, 0, 0, -10], [-10, -10, -10, -10]
# #         ]
# #         rook_pst = [
# #             [0, 0, 0, 0], [5, 10, 10, 5], [0, 0, 0, 0],
# #             [0, 0, 0, 0], [0, 0, 0, 0]
# #         ]
# #         queen_pst = [[r + b for r, b in zip(r_row, b_row)] for r_row, b_row in zip(rook_pst, bishop_pst)]
# #         king_pst = [
# #             [-20, -30, -30, -20], [-20, -30, -30, -20], [-10, -20, -20, -10],
# #             [10, 10, 10, 10], [20, 30, 30, 20]
# #         ]
        
# #         self.pst = {
# #             1: {0: pawn_pst, 1: knight_pst, 2: bishop_pst, 3: rook_pst, 4: queen_pst, 5: king_pst},
# #             0: {0: pawn_pst[::-1], 1: knight_pst[::-1], 2: bishop_pst[::-1], 3: rook_pst[::-1], 4: queen_pst[::-1], 5: king_pst[::-1]}
# #         }
        
# #         # --- Removed Transposition Table ---
        
# #         self.start_time = 0
# #         self.TIME_LIMIT = 0.49 # 490ms, a safe margin under 500ms

# #     def evaluate_board(self, chess_obj: Chess):
# #         game_result = chess_obj.game_result()
# #         if game_result is not None:
# #             if game_result == 1: return float('inf')
# #             if game_result == -1: return float('-inf')
# #             return 0

# #         score = 0
# #         for r in range(5):
# #             for c in range(4):
# #                 piece = chess_obj.any_piece_at(r, c)
# #                 if piece and piece[0] != -1:
# #                     piece_type, color = piece
# #                     value = self.piece_values[piece_type] + self.pst[color][piece_type][r][c]
# #                     score += value if color == 1 else -value
# #         return score

# #     def order_moves(self, chess_obj: Chess, moves: list):
# #         """Order moves to prioritize captures and promotions."""
# #         scored_moves = []
# #         for move in moves:
# #             score = 0
# #             (i, j), (dx, dy), promotion = move
# #             target_pos = (i + dx, j + dy)
            
# #             if promotion != -1:
# #                 score += 1000 + self.piece_values.get(promotion, 900)
            
# #             captured_piece = chess_obj.any_piece_at(target_pos[0], target_pos[1])
# #             if captured_piece and captured_piece[0] != -1:
# #                 attacker_piece = chess_obj.any_piece_at(i, j)
# #                 if attacker_piece and attacker_piece[0] != -1:
# #                     score += (10 * self.piece_values[captured_piece[0]]) - self.piece_values[attacker_piece[0]]
# #                 else:
# #                     score += self.piece_values[captured_piece[0]]
            
# #             scored_moves.append((score, move))
        
# #         scored_moves.sort(key=lambda item: item[0], reverse=True)
# #         return [move for score, move in scored_moves]

# #     # --- NEW FUNCTION: QUIESCENCE SEARCH ---
# #     def quiescence_search(self, chess_obj: Chess, alpha: float, beta: float, is_maximizing: bool):
# #         """
# #         Searches only "non-quiet" moves (captures, promotions)
# #         to get a stable evaluation.
# #         """
# #         if time.time() - self.start_time > self.TIME_LIMIT:
# #             raise TimeoutError()
            
# #         game_result = chess_obj.game_result()
# #         if game_result is not None:
# #             if game_result == 1: return float('inf')
# #             if game_result == -1: return float('-inf')
# #             return 0

# #         # "Stand-pat" score: the evaluation of the current, "quiet" position
# #         stand_pat = self.evaluate_board(chess_obj)

# #         if is_maximizing:
# #             if stand_pat >= beta:
# #                 return stand_pat # Fail-hard beta cutoff
# #             alpha = max(alpha, stand_pat)
# #         else: # Minimizing
# #             if stand_pat <= alpha:
# #                 return stand_pat # Fail-hard alpha cutoff
# #             beta = min(beta, stand_pat)

# #         piece_matrix, promotion_matrix = chess_obj.legal_moves()
# #         legal_moves = piece_matrix_to_legal_moves(piece_matrix, promotion_matrix)
        
# #         # --- QSearch: Only look at captures and promotions ---
# #         capture_moves = []
# #         for move in legal_moves:
# #             (i, j), (dx, dy), promotion = move
# #             target_pos = (i + dx, j + dy)
# #             captured_piece = chess_obj.any_piece_at(target_pos[0], target_pos[1])
            
# #             if (captured_piece and captured_piece[0] != -1) or promotion != -1:
# #                 capture_moves.append(move)
        
# #         sorted_captures = self.order_moves(chess_obj, capture_moves)

# #         for move in sorted_captures:
# #             (i, j), (dx, dy), promotion = move
# #             child_board = chess_obj.copy()
# #             child_board.make_move(i, j, dx, dy, promotion)
            
# #             # Recursively call quiescence_search, flipping the maximizing player
# #             score = self.quiescence_search(child_board, alpha, beta, not is_maximizing)

# #             if is_maximizing:
# #                 alpha = max(alpha, score)
# #                 if alpha >= beta:
# #                     break # Beta cutoff
# #             else: # Minimizing
# #                 beta = min(beta, score)
# #                 if beta <= alpha:
# #                     break # Alpha cutoff
        
# #         # Return the best score found (alpha or beta)
# #         return alpha if is_maximizing else beta

# #     def alphabeta(self, chess_obj: Chess, depth: int, alpha: float, beta: float, is_maximizing: bool):
# #         if time.time() - self.start_time > self.TIME_LIMIT:
# #             raise TimeoutError()

# #         # --- Transposition Table Removed ---
        
# #         # --- MODIFIED BASE CASE ---
# #         # When depth is 0, call quiescence search instead of evaluate_board
# #         if depth == 0 or chess_obj.game_result() is not None:
# #             return self.quiescence_search(chess_obj, alpha, beta, is_maximizing)

# #         piece_matrix, promotion_matrix = chess_obj.legal_moves()
# #         legal_moves = piece_matrix_to_legal_moves(piece_matrix, promotion_matrix)
        
# #         if not legal_moves:
# #             # If no legal moves, it's either checkmate or stalemate
# #             return self.evaluate_board(chess_obj)
        
# #         sorted_moves = self.order_moves(chess_obj, legal_moves)
        
# #         best_score = float('-inf') if is_maximizing else float('inf')

# #         if is_maximizing:
# #             for move in sorted_moves:
# #                 (i, j), (dx, dy), promotion = move
# #                 child_board = chess_obj.copy()
# #                 child_board.make_move(i, j, dx, dy, promotion)
                
# #                 eval_score = self.alphabeta(child_board, depth - 1, alpha, beta, False)
# #                 best_score = max(best_score, eval_score)
# #                 alpha = max(alpha, best_score)
                
# #                 if alpha >= beta:
# #                     break
# #         else: # Minimizing
# #             for move in sorted_moves:
# #                 (i, j), (dx, dy), promotion = move
# #                 child_board = chess_obj.copy()
# #                 child_board.make_move(i, j, dx, dy, promotion)

# #                 eval_score = self.alphabeta(child_board, depth - 1, alpha, beta, True)
# #                 best_score = min(best_score, eval_score)
# #                 beta = min(beta, eval_score)
                
# #                 if beta <= alpha:
# #                     break

# #         # --- Transposition Table Save Removed ---
        
# #         return best_score

# #     def move(self, chess_obj: Chess):
# #         self.start_time = time.time()
# #         # --- Transposition Table Clear Removed ---
        
# #         is_white_turn = chess_obj.turn == 1
        
# #         piece_matrix, promotion_matrix = chess_obj.legal_moves()
# #         legal_moves = piece_matrix_to_legal_moves(piece_matrix, promotion_matrix)
        
# #         if not legal_moves:
# #             return None
        
# #         sorted_moves = self.order_moves(chess_obj, legal_moves)
# #         best_move_found = sorted_moves[0] 
        
# #         for depth in range(1, self.max_search_depth + 1):
# #             try:
# #                 best_move_for_this_depth = self.find_best_move_at_depth(chess_obj, sorted_moves, depth, is_white_turn)
# #                 best_move_found = best_move_for_this_depth
                
# #             except TimeoutError:
# #                 # Time is up, break and return the best move
# #                 # from the *last completed* depth.
# #                 break
        
# #         return best_move_found

# #     def find_best_move_at_depth(self, chess_obj, sorted_moves, depth, is_white_turn):
# #         """Helper function to run the search for a specific depth."""
# #         best_move = sorted_moves[0]
# #         alpha, beta = float('-inf'), float('inf')
        
# #         if is_white_turn:
# #             max_eval = float('-inf')
# #             for move in sorted_moves:
# #                 (i, j), (dx, dy), promotion = move
# #                 child_board = chess_obj.copy()
# #                 child_board.make_move(i, j, dx, dy, promotion)
                
# #                 eval_score = self.alphabeta(child_board, depth - 1, alpha, beta, False)
                
# #                 if eval_score > max_eval:
# #                     max_eval = eval_score
# #                     best_move = move
# #                 alpha = max(alpha, eval_score)
# #         else: # Minimizing
# #             min_eval = float('inf')
# #             for move in sorted_moves:
# #                 (i, j), (dx, dy), promotion = move
# #                 child_board = chess_obj.copy()
# #                 child_board.make_move(i, j, dx, dy, promotion)
                
# #                 eval_score = self.alphabeta(child_board, depth - 1, alpha, beta, True)
                
# #                 if eval_score < min_eval:
# #                     min_eval = eval_score
# #                     best_move = move
# #                 beta = min(beta, eval_score)
        
# #         return best_move

# #     def reset(self):
# #         # Nothing to reset
# #         pass

# import random
# from agents.base_agent import BaseAgent
# from minichess.chess.fastchess import Chess
# from minichess.chess.fastchess_utils import piece_matrix_to_legal_moves

# class Task3Agent(BaseAgent):
#     def __init__(self, name="Task3Agent"):
#         super().__init__(name)
#         self.search_depth = 5
#         self.piece_values = {0: 100, 1: 300, 2: 310, 3: 500, 4: 900, 5: 20000}
        
#         # --- MODIFICATION ---
#         # "Contempt" factor: treat a draw as bad as losing a pawn.
#         self.draw_contempt = 300 
        
#         pawn_pst = [
#             [90, 90, 90, 90], [40, 40, 40, 40], [20, 20, 20, 20],
#             [10, 10, 10, 10], [0, 0, 0, 0]
#         ]
#         knight_pst = [
#             [-20, -10, -10, -20], [-10, 0, 0, -10], [-10, 10, 10, -10],
#             [-10, 0, 0, -10], [-20, -10, -10, -20]
#         ]
#         bishop_pst = [
#             [-10, -10, -10, -10], [-10, 10, 10, -10], [-10, 10, 10, -10],
#             [-10, 0, 0, -10], [-10, -10, -10, -10]
#         ]
#         rook_pst = [
#             [0, 0, 0, 0], [5, 10, 10, 5], [0, 0, 0, 0],
#             [0, 0, 0, 0], [0, 0, 0, 0]
#         ]
#         queen_pst = [[r + b for r, b in zip(r_row, b_row)] for r_row, b_row in zip(rook_pst, bishop_pst)]
#         king_pst = [
#             [-20, -30, -30, -20], [-20, -30, -30, -20], [-10, -20, -20, -10],
#             [10, 10, 10, 10], [20, 30, 30, 20]
#         ]
        
#         self.pst = {
#             1: {0: pawn_pst, 1: knight_pst, 2: bishop_pst, 3: rook_pst, 4: queen_pst, 5: king_pst},
#             0: {0: pawn_pst[::-1], 1: knight_pst[::-1], 2: bishop_pst[::-1], 3: rook_pst[::-1], 4: queen_pst[::-1], 5: king_pst[::-1]}
#         }

#     def evaluate_board(self, chess_obj: Chess):
#         # --- MODIFICATION ---
#         # This function now *only* calculates the static (non-terminal) score.
#         # The terminal (win/loss/draw) check was moved to alphabeta.
        
#         score = 0
#         for r in range(5):
#             for c in range(4):
#                 piece = chess_obj.any_piece_at(r, c)
#                 if piece and piece[0] != -1:
#                     piece_type, color = piece
#                     value = self.piece_values[piece_type] + self.pst[color][piece_type][r][c]
#                     score += value if color == 1 else -value
#         return score

#     def order_moves(self, chess_obj: Chess, moves: list):
#         """Order moves to prioritize captures and promotions."""
#         scored_moves = []
#         for move in moves:
#             score = 0
#             (i, j), (dx, dy), promotion = move
#             target_pos = (i + dx, j + dy)
            
#             if promotion != -1:
#                 score += 1000
            
#             captured_piece = chess_obj.any_piece_at(target_pos[0], target_pos[1])
#             if captured_piece and captured_piece[0] != -1:
#                 # Give higher priority to capturing more valuable pieces
#                 score += self.piece_values[captured_piece[0]] 
            
#             scored_moves.append((score, move))
        
#         scored_moves.sort(key=lambda item: item[0], reverse=True)
#         return [move for score, move in scored_moves]

#     def alphabeta(self, chess_obj: Chess, depth: int, alpha: float, beta: float, is_maximizing: bool):
        
#         # --- MODIFICATION ---
#         # Handle terminal nodes (win/loss/draw) first.
#         game_result = chess_obj.game_result()
#         if game_result is not None:
#             if game_result == 1: 
#                 return float('inf')  # White (Maximizer) wins
#             if game_result == -1: 
#                 return float('-inf') # Black (Minimizer) wins
            
#             # It's a draw (stalemate, etc.)
#             # If we are maximizing, a draw is bad (score -contempt)
#             # If we are minimizing, a draw is bad for us, which means
#             # it's good for the maximizer (score +contempt)
#             return -self.draw_contempt if is_maximizing else self.draw_contempt
        
#         # If not a terminal node, check for depth limit
#         if depth == 0:
#             return self.evaluate_board(chess_obj)

#         piece_matrix, promotion_matrix = chess_obj.legal_moves()
#         legal_moves = piece_matrix_to_legal_moves(piece_matrix, promotion_matrix)
        
#         # This case should be covered by game_result() (stalemate),
#         # but as a fallback, we treat it as a draw.
#         if not legal_moves:
#             return -self.draw_contempt if is_maximizing else self.draw_contempt
        
#         sorted_moves = self.order_moves(chess_obj, legal_moves)

#         if is_maximizing:
#             value = float('-inf')
#             for move in sorted_moves:
#                 (i, j), (dx, dy), promotion = move
#                 child_board = chess_obj.copy()
#                 child_board.make_move(i, j, dx, dy, promotion)
#                 value = max(value, self.alphabeta(child_board, depth - 1, alpha, beta, False))
#                 alpha = max(alpha, value)
#                 if alpha >= beta:
#                     break
#             return value
#         else:
#             value = float('inf')
#             for move in sorted_moves:
#                 (i, j), (dx, dy), promotion = move
#                 child_board = chess_obj.copy()
#                 child_board.make_move(i, j, dx, dy, promotion)
#                 value = min(value, self.alphabeta(child_board, depth - 1, alpha, beta, True))
#                 beta = min(beta, value)
#                 if beta <= alpha:
#                     break
#             return value

#     def move(self, chess_obj: Chess):
#         is_white_turn = chess_obj.turn == 1
        
#         piece_matrix, promotion_matrix = chess_obj.legal_moves()
#         legal_moves = piece_matrix_to_legal_moves(piece_matrix, promotion_matrix)
        
#         if not legal_moves:
#             return None
        
#         sorted_moves = self.order_moves(chess_obj, legal_moves)
#         best_move = sorted_moves[0]
        
#         alpha, beta = float('-inf'), float('inf')
        
#         if is_white_turn:
#             max_eval = float('-inf')
#             for move in sorted_moves:
#                 (i, j), (dx, dy), promotion = move
#                 child_board = chess_obj.copy()
#                 child_board.make_move(i, j, dx, dy, promotion)
#                 eval_score = self.alphabeta(child_board, self.search_depth - 1, alpha, beta, False)
#                 if eval_score > max_eval:
#                     max_eval = eval_score
#                     best_move = move
#                 alpha = max(alpha, eval_score)
#         else:
#             min_eval = float('inf')
#             for move in sorted_moves:
#                 (i, j), (dx, dy), promotion = move
#                 child_board = chess_obj.copy()
#                 child_board.make_move(i, j, dx, dy, promotion)
#                 eval_score = self.alphabeta(child_board, self.search_depth - 1, alpha, beta, True)
#                 if eval_score < min_eval:
#                     min_eval = eval_score
#                     best_move = move
#                 beta = min(beta, eval_score)
        
#         return best_move

#     def reset(self):
#         pass