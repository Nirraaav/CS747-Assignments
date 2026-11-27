"""
RationalAgent - wrapper for compiled extension
This file provides a fallback implementation when the compiled .so file is not available.
"""

from .base_rational_agent import BaseRationalAgent
from minichess.chess.fastchess import Chess

try:
    # Try to import the compiled extension
    import importlib.util
    import sys
    import os
    
    # Get the path to the .so file
    current_dir = os.path.dirname(os.path.abspath(__file__))
    so_file = os.path.join(current_dir, 'rational_agent.cpython-39-x86_64-linux-gnu.so')
    
    if os.path.exists(so_file):
        spec = importlib.util.spec_from_file_location('rational_agent', so_file)
        if spec and spec.loader:
            compiled_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(compiled_module)
            
            # Use the compiled class if available
            RationalAgent = compiled_module.RationalAgent
        else:
            raise ImportError("Could not load compiled module")
    else:
        raise ImportError("Compiled .so file not found")
        
except (ImportError, OSError, RuntimeError) as e:
    print(f"Warning: Could not load compiled RationalAgent ({e}). Using fallback implementation.")
    
    class RationalAgent(BaseRationalAgent):
        def __init__(self, name: str = "RationalAgent"):
            super().__init__(name)

        def move(self, chess_obj: Chess):
            """
            Fallback implementation - returns a random move.
            This should be replaced by the compiled extension when available.
            """
            import random
            from minichess.chess.fastchess_utils import piece_matrix_to_legal_moves
            
            piece_matrix, promotion_matrix = chess_obj.legal_moves()
            legal_moves = piece_matrix_to_legal_moves(piece_matrix, promotion_matrix)
            
            if legal_moves:
                return random.choice(legal_moves)
            return None

        def reset(self):
            '''Reset internal state if any'''
            pass
