# Player 2: follows the ball, a little slower than a human can move, and only reacts once the ball
# is heading its way.
class PlayerAI < PlayerBase
  DEAD_ZONE = 14.0
  SPEED_FACTOR = 0.8 # so the AI can be beaten

  def initialize
    super("AI", :right)
  end

  def think(game, dt)
    ball = game.ball
    target = ball.vx > 0 ? ball.y : game.height / 2.0
    offset = target - center_y
    return 0 if offset.abs < DEAD_ZONE
    offset < 0 ? -1 : 1
  end

  def update(game, dt)
    move(game, think(game, dt) * SPEED * SPEED_FACTOR * dt)
  end

  def color
    [1.0, 0.55, 0.45]
  end
end
