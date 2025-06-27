import numpy as np
import trueskill

from xai.dataloading.base import Label


def process_round_robin_trueskill(games_array):
    """
    Process round-robin games with TrueSkill ratings

    Args:
        games_array: numpy array of shape (n_games, 3) with [player0, player1, outcome]
                    where outcome uses Label enum values:
                    - Label.P1_IS_BETTER: player1 is better than player0
                    - Label.SIMILAR: players are similar
                    - Label.P0_IS_BETTER: player0 is better than player1

    Returns:
        dict: player_id -> {'mu': float, 'sigma': float, 'conservative_rating': float, 'rating_object': Rating}
    """

    # Initialize TrueSkill environment
    env = trueskill.TrueSkill(
        mu=25.0,
        sigma=25.0 / 3.0,
        beta=25.0 / 6.0,
        tau=25.0 / 300.0,
        draw_probability=0.1,
    )
    trueskill.setup(env=env)

    # Initialize player ratings
    players = {}
    unique_players = np.unique(games_array[:, :2])

    for player_id in unique_players:
        players[player_id] = trueskill.Rating()

    # Process each game
    for game in games_array:
        player0_id, player1_id, outcome = game

        p0_rating = players[player0_id]
        p1_rating = players[player1_id]

        # Use Label enum directly
        if outcome == Label.P1_IS_BETTER:  # Player1 is better than player0
            new_p1, new_p0 = trueskill.rate_1vs1(p1_rating, p0_rating)
        elif outcome == Label.P0_IS_BETTER:  # Player0 is better than player1
            new_p0, new_p1 = trueskill.rate_1vs1(p0_rating, p1_rating)
        elif outcome == Label.SIMILAR:  # Players are similar
            new_p0, new_p1 = trueskill.rate_1vs1(p0_rating, p1_rating, drawn=True)
        else:
            raise ValueError(f"Unknown Label outcome: {outcome}")

        # Update ratings
        players[player0_id] = new_p0
        players[player1_id] = new_p1

    # Return results with conservative skill estimates
    results = {}
    for player_id, rating in players.items():
        conservative_rating = rating.mu - 3 * rating.sigma
        results[player_id] = {
            "mu": rating.mu,
            "sigma": rating.sigma,
            "conservative_rating": conservative_rating,
        }

    return results


# Example usage
def example_usage():
    # Sample data: [player0, player1, outcome]
    # outcome using Label enum values directly
    games = np.array(
        [
            [0, 1, Label.P1_IS_BETTER],  # Player1 (id=1) is better than player0 (id=0)
            [0, 2, Label.SIMILAR],  # Player0 (id=0) similar to player1 (id=2)
            [1, 2, Label.P0_IS_BETTER],  # Player0 (id=1) is better than player1 (id=2)
            [
                0,
                1,
                Label.P1_IS_BETTER,
            ],  # Player1 (id=1) is better than player0 (id=0) again
            [0, 2, Label.P1_IS_BETTER],  # Player1 (id=2) is better than player0 (id=0)
            [1, 2, Label.SIMILAR],  # Player0 (id=1) similar to player1 (id=2)
        ]
    )

    # Process games
    ratings = process_round_robin_trueskill(games)

    # Display results sorted by conservative rating
    print("Final Ratings (sorted by conservative skill):")
    print("-" * 60)

    sorted_players = sorted(
        ratings.items(), key=lambda x: x[1]["conservative_rating"], reverse=True
    )

    for player_id, stats in sorted_players:
        print(
            f"Player {player_id}: "
            f"μ={stats['mu']:.2f}, "
            f"σ={stats['sigma']:.2f}, "
            f"Conservative={stats['conservative_rating']:.2f}"
        )


if __name__ == "__main__":
    example_usage()
