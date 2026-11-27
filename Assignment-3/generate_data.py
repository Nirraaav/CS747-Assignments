import numpy as np
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import time
# --- FIX: Import from the correct location ---
from minichess.chess.chess_helpers import get_initial_chess_object
from agents.task2_agent import Task2Agent # Using our best search agent as the "teacher"

import warnings
warnings.filterwarnings('ignore')

NUM_GAMES = 2000 # Reduced for testing - change back to 2000 for full dataset
BOARD_CONFIG_NAME = "5x4microchess" # Name of the board file (without .board extension)
MAX_PROCESSES = None # Set to None to use all available cores, or specify a number

# --- Move Conversion Utilities ---
# We need to convert a move tuple into a single unique number (0-1999)
# so the neural network can predict it.
PROMOTION_OFFSET = 400 
BOARD_SIZE = 20 # 5x4

def move_to_index(move):
    """Converts a move tuple to a unique integer index."""
    (start_i, start_j), (delta_i, delta_j), promotion = move
    start_square = start_i * 4 + start_j
    end_square = (start_i + delta_i) * 4 + (start_j + delta_j)

    if promotion != -1:
        promo_type_index = promotion - 1
        return PROMOTION_OFFSET + start_square * 20 + end_square * 4 + promo_type_index
    
    return start_square * BOARD_SIZE + end_square

def generate_game_data():
    """Plays one game between two Task2Agents and returns the collected data."""
    # This initialization is now correct because of the fixed import
    chess_game = get_initial_chess_object(BOARD_CONFIG_NAME)
    agent1 = Task2Agent()
    agent2 = Task2Agent()
    
    game_states = []
    game_moves = []

    while chess_game.game_result() is None:
        current_agent = agent1 if chess_game.turn == 1 else agent2
        
        board_state = chess_game.agent_board_state()
        best_move = current_agent.move(chess_game.copy())
        
        if best_move is None:
            break
            
        game_states.append(board_state)
        game_moves.append(move_to_index(best_move))
        
        (i, j), (dx, dy), promotion = best_move
        chess_game.make_move(i, j, dx, dy, promotion)
        
    return game_states, game_moves

def generate_games_batch(num_games):
    """Generate a batch of games for parallel processing."""
    batch_states = []
    batch_moves = []
    
    for _ in range(num_games):
        states, moves = generate_game_data()
        batch_states.extend(states)
        batch_moves.extend(moves)
    
    return batch_states, batch_moves

if __name__ == '__main__':
    print(f"Generating training data from {NUM_GAMES} self-play games...")
    
    # Determine number of processes to use
    num_processes = MAX_PROCESSES if MAX_PROCESSES is not None else cpu_count()
    games_per_process = NUM_GAMES // num_processes
    remaining_games = NUM_GAMES % num_processes
    
    print(f"Using {num_processes} processes with {games_per_process} games each")
    
    # Create batches for each process
    batches = [games_per_process] * num_processes
    # Add remaining games to the first batch
    if remaining_games > 0:
        batches[0] += remaining_games
    
    start_time = time.time()
    
    # Use multiprocessing to generate games in parallel
    with Pool(processes=num_processes) as pool:
        results = list(tqdm(
            pool.imap(generate_games_batch, batches),
            total=num_processes,
            desc="Processing batches"
        ))
    
    # Combine results from all processes
    all_states = []
    all_moves = []
    
    for batch_states, batch_moves in results:
        all_states.extend(batch_states)
        all_moves.extend(batch_moves)

    # Save the data to a file
    np.savez_compressed(
        "training_data.npz", 
        states=np.array(all_states, dtype=np.float32), 
        moves=np.array(all_moves, dtype=np.int64)
    )

    end_time = time.time()
    print(f"\nData generation complete!")
    print(f"Total positions saved: {len(all_states)}")
    print(f"Time taken: {end_time - start_time:.2f} seconds")
    print("Data saved to 'training_data.npz'")