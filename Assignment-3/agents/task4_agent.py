import time
import random
from agents.base_agent import BaseAgent
from minichess.chess.fastchess import Chess
from minichess.chess.fastchess_utils import piece_matrix_to_legal_moves

class Task4Agent(BaseAgent):
    def __init__(self, name="Task4Agent"):
        super().__init__(name)
        
        # Piece values inspired by sunfish but adapted for micro chess
        self.piece_values = {
            0: 100,   # Pawn
            1: 280,   # Knight  
            2: 320,   # Bishop
            3: 479,   # Rook
            4: 929,   # Queen
            5: 60000  # King
        }
        
        # Piece-square tables adapted from sunfish for 5x4 micro chess board
        # Values are normalized to fit the smaller board
        self.pawn_pst = [
            [78, 83, 86, 73],    # Rank 4 (promotion rank)
            [7, 29, 21, 44],     # Rank 3
            [-17, 16, -2, 15],   # Rank 2  
            [-26, 3, 10, 9],     # Rank 1
            [0, 0, 0, 0]         # Rank 0 (starting)
        ]
        
        self.knight_pst = [
            [-3, -6, 100, -36],  # Rank 4
            [10, 67, 1, 74],     # Rank 3
            [24, 24, 45, 37],    # Rank 2
            [-1, 5, 31, 21],     # Rank 1
            [-23, -15, 2, 0]     # Rank 0
        ]
        
        self.bishop_pst = [
            [-11, 20, 35, -42],  # Rank 4
            [-9, 39, -32, 41],   # Rank 3
            [25, 17, 20, 34],    # Rank 2
            [13, 10, 17, 23],    # Rank 1
            [19, 20, 11, 6]      # Rank 0
        ]
        
        self.rook_pst = [
            [35, 29, 33, 4],     # Rank 4
            [55, 29, 56, 67],    # Rank 3
            [19, 35, 28, 33],    # Rank 2
            [0, 5, 16, 13],      # Rank 1
            [-30, -24, -18, 5]   # Rank 0
        ]
        
        self.queen_pst = [
            [6, 1, -8, -104],    # Rank 4
            [14, 32, 60, -10],   # Rank 3
            [-2, 43, 32, 60],    # Rank 2
            [1, -16, 22, 17],    # Rank 1
            [-39, -30, -31, -13] # Rank 0
        ]
        
        self.king_pst = [
            [-32, 10, 55, 56],   # Rank 4 (endgame king activity)
            [-62, 12, -57, 44],  # Rank 3
            [-55, 50, 11, -4],   # Rank 2
            [-55, -43, -52, -28], # Rank 1
            [17, 30, -3, -14]    # Rank 0 (safety)
        ]
        
        # Store piece square tables for both colors
        self.piece_square_tables = {
            1: {  # White
                0: self.pawn_pst,
                1: self.knight_pst,
                2: self.bishop_pst,
                3: self.rook_pst,
                4: self.queen_pst,
                5: self.king_pst
            },
            0: {  # Black (flipped tables)
                0: self.pawn_pst[::-1],
                1: self.knight_pst[::-1],
                2: self.bishop_pst[::-1],
                3: self.rook_pst[::-1],
                4: self.queen_pst[::-1],
                5: self.king_pst[::-1]
            }
        }
        
        # Search parameters
        self.search_depth = 5
        self.transposition_table = {}
        self.move_history = []
        
        # Evaluation parameters inspired by sunfish
        self.mate_value = 50000
        self.draw_penalty = -50
        
    def evaluate_position(self, chess_obj: Chess):
        """Enhanced evaluation function based on sunfish approach"""
        # Check for terminal positions first
        game_result = chess_obj.game_result()
        if game_result is not None:
            if game_result == 1:    # White wins
                return self.mate_value
            elif game_result == -1: # Black wins  
                return -self.mate_value
            else:                   # Draw
                return self.draw_penalty
        
        score = 0
        white_pieces = []
        black_pieces = []
        
        # Material and positional evaluation
        for r in range(5):
            for c in range(4):
                piece = chess_obj.any_piece_at(r, c)
                if piece and piece[0] != -1:
                    piece_type, color = piece
                    
                    # Material value
                    material_value = self.piece_values[piece_type]
                    
                    # Positional value from piece-square tables
                    positional_value = self.piece_square_tables[color][piece_type][r][c]
                    
                    total_value = material_value + positional_value
                    
                    if color == 1:  # White
                        score += total_value
                        white_pieces.append((piece_type, r, c))
                    else:  # Black
                        score -= total_value
                        black_pieces.append((piece_type, r, c))
        
        # Additional evaluation factors inspired by sunfish
        
        # Mobility bonus (inspired by sunfish's move generation consideration)
        piece_matrix, promotion_matrix = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(piece_matrix, promotion_matrix)
        mobility_bonus = len(legal_moves) * 2
        
        if chess_obj.turn == 1:  # White to move
            score += mobility_bonus
        else:  # Black to move
            score -= mobility_bonus
            
        # King safety evaluation
        score += self.evaluate_king_safety(chess_obj, white_pieces, black_pieces)
        
        # Pawn structure bonus
        score += self.evaluate_pawn_structure(chess_obj, white_pieces, black_pieces)
        
        # Endgame evaluation adjustments
        total_material = len(white_pieces) + len(black_pieces)
        if total_material <= 6:  # Endgame
            score += self.evaluate_endgame(chess_obj, white_pieces, black_pieces)
        
        return score
    
    def evaluate_king_safety(self, chess_obj: Chess, white_pieces, black_pieces):
        """Evaluate king safety similar to sunfish approach"""
        safety_score = 0
        
        # Find kings
        white_king_pos = None
        black_king_pos = None
        
        for piece_type, r, c in white_pieces:
            if piece_type == 5:  # King
                white_king_pos = (r, c)
                break
                
        for piece_type, r, c in black_pieces:
            if piece_type == 5:  # King
                black_king_pos = (r, c)
                break
        
        if white_king_pos and black_king_pos:
            # Penalize king exposure in opening/middlegame
            wr, wc = white_king_pos
            br, bc = black_king_pos
            
            # White king safety (prefer back rank early game)
            if wr > 2:  # King advanced too early
                safety_score -= 30
                
            # Black king safety  
            if br < 2:  # King advanced too early
                safety_score += 30
                
            # King activity in endgame is handled by piece-square tables
        
        return safety_score
    
    def evaluate_pawn_structure(self, chess_obj: Chess, white_pieces, black_pieces):
        """Evaluate pawn structure"""
        pawn_score = 0
        
        white_pawns = [(r, c) for piece_type, r, c in white_pieces if piece_type == 0]
        black_pawns = [(r, c) for piece_type, r, c in black_pieces if piece_type == 0]
        
        # Passed pawn bonus
        for r, c in white_pawns:
            is_passed = True
            for br, bc in black_pawns:
                if bc == c and br < r:  # Black pawn blocking
                    is_passed = False
                    break
            if is_passed:
                pawn_score += 20 * (4 - r)  # More bonus closer to promotion
                
        for r, c in black_pawns:
            is_passed = True  
            for wr, wc in white_pawns:
                if wc == c and wr > r:  # White pawn blocking
                    is_passed = False
                    break
            if is_passed:
                pawn_score -= 20 * r  # More bonus closer to promotion
        
        return pawn_score
    
    def evaluate_endgame(self, chess_obj: Chess, white_pieces, black_pieces):
        """Endgame-specific evaluation"""
        endgame_score = 0
        
        # King activity bonus in endgame (centralization)
        for piece_type, r, c in white_pieces:
            if piece_type == 5:  # King
                # Bonus for central squares
                center_distance = abs(r - 2) + abs(c - 1.5)
                endgame_score += int(10 - center_distance * 3)
                
        for piece_type, r, c in black_pieces:
            if piece_type == 5:  # King
                center_distance = abs(r - 2) + abs(c - 1.5)
                endgame_score -= int(10 - center_distance * 3)
        
        return endgame_score
    
    def order_moves(self, chess_obj: Chess, moves: list):
        """Advanced move ordering inspired by sunfish"""
        scored_moves = []
        
        for move in moves:
            score = 0
            (i, j), (dx, dy), promotion = move
            target_pos = (i + dx, j + dy)
            
            # Get moving piece
            moving_piece = chess_obj.any_piece_at(i, j)
            if not moving_piece or moving_piece[0] == -1:
                continue
                
            piece_type, color = moving_piece
            
            # Promotion moves (highest priority)
            if promotion != -1:
                score += 2000 + self.piece_values[promotion]
            
            # Capture moves (MVV-LVA ordering)
            captured_piece = chess_obj.any_piece_at(target_pos[0], target_pos[1])
            if captured_piece and captured_piece[0] != -1:
                victim_value = self.piece_values[captured_piece[0]]
                attacker_value = self.piece_values[piece_type]
                score += 1000 + victim_value - attacker_value // 10
            
            # Positional improvement
            old_pos_value = self.piece_square_tables[color][piece_type][i][j]
            new_pos_value = self.piece_square_tables[color][piece_type][target_pos[0]][target_pos[1]]
            score += new_pos_value - old_pos_value
            
            scored_moves.append((score, move))
        
        scored_moves.sort(key=lambda x: x[0], reverse=True)
        return [move for score, move in scored_moves]
    
    def alpha_beta_search(self, chess_obj: Chess, depth: int, alpha: float, beta: float, is_maximizing: bool):
        """Alpha-beta search with transposition table"""
        
        # Terminal node check
        if depth == 0 or chess_obj.game_result() is not None:
            return self.evaluate_position(chess_obj)
        
        # Transposition table lookup (use FEN; Chess has no `.board`)
        board_key = chess_obj.fen()
        tt_key = (board_key, depth, is_maximizing)
        if tt_key in self.transposition_table:
            return self.transposition_table[tt_key]
        
        # Generate and order moves
        piece_matrix, promotion_matrix = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(piece_matrix, promotion_matrix)
        
        if not legal_moves:
            result = self.evaluate_position(chess_obj)
            self.transposition_table[tt_key] = result
            return result
        
        ordered_moves = self.order_moves(chess_obj, legal_moves)
        
        if is_maximizing:
            max_eval = float('-inf')
            for move in ordered_moves:
                (i, j), (dx, dy), promotion = move
                child_board = chess_obj.copy()
                child_board.make_move(i, j, dx, dy, promotion)
                
                eval_score = self.alpha_beta_search(child_board, depth - 1, alpha, beta, False)
                max_eval = max(max_eval, eval_score)
                alpha = max(alpha, eval_score)
                if beta <= alpha:
                    break
            self.transposition_table[tt_key] = max_eval
            return max_eval
        else:
            min_eval = float('inf')
            for move in ordered_moves:
                (i, j), (dx, dy), promotion = move
                child_board = chess_obj.copy()
                child_board.make_move(i, j, dx, dy, promotion)
                
                eval_score = self.alpha_beta_search(child_board, depth - 1, alpha, beta, True)
                min_eval = min(min_eval, eval_score)
                beta = min(beta, eval_score)
                if beta <= alpha:
                    break
            self.transposition_table[tt_key] = min_eval
            return min_eval
    
    def move(self, chess_obj: Chess):
        """Main move selection using iterative deepening inspired by sunfish"""
        start_time = time.time()
        time_limit = 0.4  # Leave some buffer under 0.5s limit
        
        is_white_turn = chess_obj.turn == 1
        
        # Generate legal moves
        piece_matrix, promotion_matrix = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(piece_matrix, promotion_matrix)
        
        if not legal_moves:
            return None
            
        if len(legal_moves) == 1:
            return legal_moves[0]
        
        best_move = legal_moves[0]
        
        # Iterative deepening search (inspired by sunfish)
        for current_depth in range(1, self.search_depth + 1):
            if time.time() - start_time > time_limit:
                break
                
            current_best = None
            best_score = float('-inf') if is_white_turn else float('inf')
            
            ordered_moves = self.order_moves(chess_obj, legal_moves)
            
            for move in ordered_moves:
                if time.time() - start_time > time_limit:
                    break
                    
                (i, j), (dx, dy), promotion = move
                child_board = chess_obj.copy()
                child_board.make_move(i, j, dx, dy, promotion)
                
                # Search with alpha-beta
                if is_white_turn:
                    score = self.alpha_beta_search(child_board, current_depth - 1, 
                                                 float('-inf'), float('inf'), False)
                    if score > best_score:
                        best_score = score
                        current_best = move
                else:
                    score = self.alpha_beta_search(child_board, current_depth - 1,
                                                 float('-inf'), float('inf'), True) 
                    if score < best_score:
                        best_score = score
                        current_best = move
            
            if current_best is not None:
                best_move = current_best
        
        # Store move in history for repetition detection
        self.move_history.append(best_move)
        if len(self.move_history) > 100:  # Keep recent history
            self.move_history.pop(0)
            
        return best_move
    
    def reset(self):
        """Reset agent state"""
        self.transposition_table.clear()
        self.move_history.clear()