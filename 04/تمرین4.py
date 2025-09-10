import random

def play_game():
    choices = ["Rock", "Paper", "Scissors"]
    player1 = random.choice(choices)
    player2 = random.choice(choices)
    
    print(f"Player 1: {player1}")
    print(f"Player 2: {player2}")
    
    if player1 == player2:
        print("It's a tie!")
    elif (player1 == "Rock" and player2 == "Scissors") or \
         (player1 == "Paper" and player2 == "Rock") or \
         (player1 == "Scissors" and player2 == "Paper"):
        print("Player 1 wins!")
    else:
        print("Player 2 wins!")

# اجرای بازی برای 5 دور
for i in range(5):
    print(f"\nRound {i+1}:")
    play_game()