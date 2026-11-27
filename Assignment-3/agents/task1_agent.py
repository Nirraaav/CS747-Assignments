import random
from agents.base_agent import BaseAgent
from minichess.chess.fastchess import Chess
from minichess.chess.fastchess_utils import piece_matrix_to_legal_moves

class Task1Agent(BaseAgent):
    def __init__(self, name="Task1Agent"):
        super().__init__(name)
        self.piece_values = {0: 100, 1: 300, 2: 310, 3: 500, 4: 900, 5: 20000} # Pawn, Knight, Bishop, Rook, Queen, King

        self.draw_penalty = 100
        self.promotion_scores = {
            1: self.piece_values[1] - self.piece_values[0], # Knight
            2: self.piece_values[2] - self.piece_values[0], # Bishop
            3: self.piece_values[3] - self.piece_values[0], # Rook
            4: self.piece_values[4] - self.piece_values[0]  # Queen
        }

    def order_moves(self, chess_obj: Chess, moves: list):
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

    def evaluate_board(self, chess_obj: Chess):
        score = 0
        for r in range(5):
            for c in range(4):
                piece = chess_obj.any_piece_at(r, c)
                if piece and piece[0] != -1:
                    piece_type, color = piece
                    score += self.piece_values[piece_type] if color == 1 else -self.piece_values[piece_type]
        return score
    
    def get_material_change(self, chess_obj: Chess, move: tuple):
        (i, j), (dx, dy), promotion = move
        change = 0
        
        target_pos = (i + dx, j + dy)
        captured_piece = chess_obj.any_piece_at(target_pos[0], target_pos[1])
        if captured_piece and captured_piece[0] != -1:
            change += self.piece_values[captured_piece[0]]
        
        if promotion != -1:
            change += self.promotion_scores[promotion]
            
        return change

    def move(self, chess_obj: Chess):
        is_white_turn = chess_obj.turn == 1
        
        piece_matrix, promotion_matrix = chess_obj.legal_moves()
        legal_moves_ply1 = piece_matrix_to_legal_moves(piece_matrix, promotion_matrix)
        
        if not legal_moves_ply1:
            return None
        
        initial_score = self.evaluate_board(chess_obj)
        
        sorted_moves_ply1 = self.order_moves(chess_obj, legal_moves_ply1)
        best_move = sorted_moves_ply1[0]
        
        if is_white_turn:
            max_eval = float('-inf')
            alpha = float('-inf') 
            
            for move_ply1 in sorted_moves_ply1:
                (i, j), (dx, dy), promotion = move_ply1
                
                change_ply1 = self.get_material_change(chess_obj, move_ply1)
                score_ply1 = initial_score + change_ply1
                
                child_board_ply1 = chess_obj.copy()
                child_board_ply1.make_move(i, j, dx, dy, promotion)
                
                min_reply_eval = float('inf')
                
                pm_ply2, prom_ply2 = child_board_ply1.legal_moves()
                legal_moves_ply2 = piece_matrix_to_legal_moves(pm_ply2, prom_ply2)

                if not legal_moves_ply2:
                    game_result = child_board_ply1.game_result()
                    if game_result == 1:
                        min_reply_eval = float('inf')
                    elif game_result == -1:
                        min_reply_eval = float('-inf')
                    else:
                        min_reply_eval = -self.draw_penalty
                else:
                    sorted_moves_ply2 = self.order_moves(child_board_ply1, legal_moves_ply2)
                    for move_ply2 in sorted_moves_ply2:
                        change_ply2 = self.get_material_change(child_board_ply1, move_ply2)
                        score_ply2 = score_ply1 - change_ply2
                        
                        min_reply_eval = min(min_reply_eval, score_ply2)
                        
                        if min_reply_eval <= alpha:
                            break 
                
                if min_reply_eval > max_eval:
                    max_eval = min_reply_eval
                    best_move = move_ply1
                
                alpha = max(alpha, max_eval)

        else: # Black's turn (Minimizing)
            min_eval = float('inf')
            beta = float('inf')

            for move_ply1 in sorted_moves_ply1:
                (i, j), (dx, dy), promotion = move_ply1
                change_ply1 = self.get_material_change(chess_obj, move_ply1)
                score_ply1 = initial_score - change_ply1
                
                child_board_ply1 = chess_obj.copy()
                child_board_ply1.make_move(i, j, dx, dy, promotion)
                
                max_reply_eval = float('-inf')
                
                pm_ply2, prom_ply2 = child_board_ply1.legal_moves()
                legal_moves_ply2 = piece_matrix_to_legal_moves(pm_ply2, prom_ply2)
                
                if not legal_moves_ply2:
                    game_result = child_board_ply1.game_result()
                    if game_result == 1:
                        max_reply_eval = float('inf')  # White won
                    elif game_result == -1:
                        max_reply_eval = float('-inf') # Black won
                    else:
                        max_reply_eval = self.draw_penalty
                else:
                    sorted_moves_ply2 = self.order_moves(child_board_ply1, legal_moves_ply2)
                    for move_ply2 in sorted_moves_ply2:
                        change_ply2 = self.get_material_change(child_board_ply1, move_ply2)
                        score_ply2 = score_ply1 + change_ply2
                        max_reply_eval = max(max_reply_eval, score_ply2)
                        
                        if max_reply_eval >= beta:
                            break 
                            
                if max_reply_eval < min_eval:
                    min_eval = max_reply_eval
                    best_move = move_ply1
                
                beta = min(beta, min_eval)

        return best_move

    def reset(self):
        pass