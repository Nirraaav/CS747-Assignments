# -*- coding: utf-8 -*-
"""
Task 3 Agent (Optimized Chess Engine for Micro Chess)
Fast and effective agent optimized for micro chess competition.
"""
import random
from agents.base_agent import BaseAgent
from minichess.chess.fastchess import Chess
from minichess.chess.fastchess_utils import piece_matrix_to_legal_moves


class Task3Agent(BaseAgent):
    def __init__(self, name="Task3Agent"):
        super().__init__(name)
        self.search_depth = 4
        
        # Optimized piece values for micro chess
        self.piece_values = {0: 100, 1: 320, 2: 330, 3: 500, 4: 950, 5: 20000}
        
        # Position-square tables optimized for micro chess
        self.pawn_pst = [
            [200, 200, 200, 200],  # Promotion rank
            [100, 110, 110, 100],
            [20, 30, 30, 20],
            [5, 10, 10, 5],
            [0, 0, 0, 0]
        ]
        
        self.knight_pst = [
            [-50, -40, -40, -50],
            [-40, -20, 0, -40],
            [-30, 5, 15, -30],
            [-30, 0, 5, -30],
            [-50, -40, -40, -50]
        ]
        
        self.bishop_pst = [
            [-20, -10, -10, -20],
            [-10, 5, 5, -10],
            [-10, 10, 15, -10],
            [-10, 5, 5, -10],
            [-20, -10, -10, -20]
        ]
        
        self.rook_pst = [
            [0, 5, 5, 0],
            [5, 10, 10, 5],
            [-5, 0, 0, -5],
            [-5, 0, 0, -5],
            [0, 5, 5, 0]
        ]
        
        self.queen_pst = [
            [-20, -10, -10, -20],
            [-10, 0, 5, -10],
            [-10, 5, 10, -10],
            [-10, 0, 5, -10],
            [-20, -10, -10, -20]
        ]
        
        self.king_pst = [
            [-30, -40, -40, -30],
            [-30, -40, -40, -30],
            [-30, -40, -40, -30],
            [-20, -30, -30, -20],
            [-10, -20, -20, -10]
        ]
        
        # Store PSTs for both colors
        self.pst = {
            1: {  # White
                0: self.pawn_pst, 1: self.knight_pst, 2: self.bishop_pst,
                3: self.rook_pst, 4: self.queen_pst, 5: self.king_pst
            },
            0: {  # Black (flipped)
                0: self.pawn_pst[::-1], 1: self.knight_pst[::-1], 2: self.bishop_pst[::-1],
                3: self.rook_pst[::-1], 4: self.queen_pst[::-1], 5: self.king_pst[::-1]
            }
        }
        
        # Transposition table
        self.transposition_table = {}
        self.max_tt_size = 5000
        
    def reset(self):
        """Reset transposition table for new game."""
        self.transposition_table.clear()

    def evaluate_position(self, chess_obj: Chess):
        """Comprehensive position evaluation."""
        # Game over check
        result = chess_obj.game_result()
        if result == 1: return 10000   # White wins
        if result == -1: return -10000  # Black wins
        if result == 0: return 0        # Draw

        score = 0
        
        # Material and positional evaluation
        for r in range(5):
            for c in range(4):
                piece = chess_obj.any_piece_at(r, c)
                if piece and piece[0] != -1:
                    piece_type, color = piece
                    
                    # Base material value
                    material_value = self.piece_values[piece_type]
                    
                    # Positional bonus from PST
                    positional_bonus = self.pst[color][piece_type][r][c]
                    
                    # Combine material and positional
                    total_value = material_value + positional_bonus
                    
                    # Apply to score
                    score += total_value if color == 1 else -total_value
        
        # Add small random factor to avoid draws
        score += random.randint(-5, 5)
        
        return score

    def order_moves(self, chess_obj: Chess, moves):
        """Order moves for better alpha-beta performance."""
        scored_moves = []
        
        for move in moves:
            score = 0
            (i, j), (dx, dy), promotion = move
            
            # Promotion moves first
            if promotion != -1:
                score += 2000 + self.piece_values[promotion]
            
            # Captures
            target_pos = (i + dx, j + dy)
            if 0 <= target_pos[0] < 5 and 0 <= target_pos[1] < 4:
                captured_piece = chess_obj.any_piece_at(target_pos[0], target_pos[1])
                if captured_piece and captured_piece[0] != -1:
                    moving_piece = chess_obj.any_piece_at(i, j)
                    if moving_piece and moving_piece[0] != -1:
                        # MVV-LVA: Most Valuable Victim - Least Valuable Attacker
                        score += self.piece_values[captured_piece[0]] - moving_piece[0] * 10
            
            # Center control
            if target_pos[0] in [1, 2, 3] and target_pos[1] in [1, 2]:
                score += 50
            
            scored_moves.append((score, move))
        
        # Sort by score descending
        scored_moves.sort(key=lambda x: x[0], reverse=True)
        return [move for score, move in scored_moves]

    def alphabeta(self, chess_obj: Chess, depth: int, alpha: float, beta: float, maximizing: bool):
        """Alpha-beta minimax with transposition table."""
        # Check transposition table
        position_key = chess_obj.fen()
        if position_key in self.transposition_table:
            stored_depth, stored_value = self.transposition_table[position_key]
            if stored_depth >= depth:
                return stored_value
        
        # Terminal node
        if depth == 0:
            eval_score = self.evaluate_position(chess_obj)
            if len(self.transposition_table) < self.max_tt_size:
                self.transposition_table[position_key] = (depth, eval_score)
            return eval_score
        
        # Generate moves
        piece_matrix, promotion_matrix = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(piece_matrix, promotion_matrix)
        
        if not legal_moves:
            eval_score = self.evaluate_position(chess_obj)
            if len(self.transposition_table) < self.max_tt_size:
                self.transposition_table[position_key] = (depth, eval_score)
            return eval_score
        
        # Order moves for better pruning
        ordered_moves = self.order_moves(chess_obj, legal_moves)
        
        if maximizing:
            max_eval = float('-inf')
            for move in ordered_moves:
                (i, j), (dx, dy), promotion = move
                child_board = chess_obj.copy()
                child_board.make_move(i, j, dx, dy, promotion)
                
                eval_score = self.alphabeta(child_board, depth - 1, alpha, beta, False)
                max_eval = max(max_eval, eval_score)
                alpha = max(alpha, eval_score)
                
                if beta <= alpha:
                    break  # Beta cutoff
            
            if len(self.transposition_table) < self.max_tt_size:
                self.transposition_table[position_key] = (depth, max_eval)
            return max_eval
        else:
            min_eval = float('inf')
            for move in ordered_moves:
                (i, j), (dx, dy), promotion = move
                child_board = chess_obj.copy()
                child_board.make_move(i, j, dx, dy, promotion)
                
                eval_score = self.alphabeta(child_board, depth - 1, alpha, beta, True)
                min_eval = min(min_eval, eval_score)
                beta = min(beta, eval_score)
                
                if beta <= alpha:
                    break  # Alpha cutoff
            
            if len(self.transposition_table) < self.max_tt_size:
                self.transposition_table[position_key] = (depth, min_eval)
            return min_eval

    def move(self, chess_obj: Chess):
        """Select the best move using minimax search."""
        piece_matrix, promotion_matrix = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(piece_matrix, promotion_matrix)
        
        if not legal_moves:
            return None
        if len(legal_moves) == 1:
            return legal_moves[0]
        
        # Order moves
        ordered_moves = self.order_moves(chess_obj, legal_moves)
        
        # Iterative deepening for better time management
        best_move = ordered_moves[0]
        is_maximizing = chess_obj.turn == 1
        
        # Start with depth 1 and increase
        for current_depth in range(1, self.search_depth + 1):
            temp_best_move = best_move
            best_eval = float('-inf') if is_maximizing else float('inf')
            
            alpha, beta = float('-inf'), float('inf')
            
            for move in ordered_moves:
                (i, j), (dx, dy), promotion = move
                child_board = chess_obj.copy()
                child_board.make_move(i, j, dx, dy, promotion)
                
                eval_score = self.alphabeta(child_board, current_depth - 1, alpha, beta, not is_maximizing)
                
                if is_maximizing and eval_score > best_eval:
                    best_eval = eval_score
                    temp_best_move = move
                    alpha = max(alpha, eval_score)
                elif not is_maximizing and eval_score < best_eval:
                    best_eval = eval_score
                    temp_best_move = move
                    beta = min(beta, eval_score)
            
            best_move = temp_best_move
        
        return best_move

    def close(self):
        """Called at the end of the game."""
        pass
