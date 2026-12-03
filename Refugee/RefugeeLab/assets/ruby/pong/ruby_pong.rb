# The whole game: moving the ball, collisions, scoring and drawing. Rust creates a RubyPong and two
# players, registers them, then calls `update(dt)` and `render` every frame.
# Drawing goes through `rect` and `text`, which ask Rust to draw.
class RubyPong
  Ball = Struct.new(:x, :y, :vx, :vy)

  BALL_SIZE = 16.0
  START_SPEED = 380.0
  MAX_SPEED = 900.0
  SERVE_DELAY = 1.0

  attr_reader :width, :height, :ball, :players

  def initialize(width = 1280.0, height = 720.0)
    @width = width
    @height = height
    @players = []
    @ball = Ball.new(0.0, 0.0, 0.0, 0.0)
    @wait = SERVE_DELAY
  end

  # Adds a player and puts its paddle in place. The ball is served once both are in.
  def register(player)
    @players << player
    player.reset(self)
    serve(1) if @players.length == 2
    player
  end

  def update(dt)
    return unless @players.length == 2
    @players.each { |player| player.update(self, dt) }
    if @wait > 0.0
      @wait -= dt
      return
    end
    move_ball(dt)
  end

  def render
    rect(0.0, 0.0, @width, @height, [0.004, 0.006, 0.012])
    # Dashed centre line.
    y = 10.0
    while y < @height
      rect(@width / 2.0 - 3.0, y, 6.0, 24.0, [0.06, 0.07, 0.1])
      y += 48.0
    end
    @players.each { |player| player.render(self) }
    rect(@ball.x - BALL_SIZE / 2.0, @ball.y - BALL_SIZE / 2.0, BALL_SIZE, BALL_SIZE, [1.0, 1.0, 1.0])
    return if @players.length < 2
    text("#{@players[0].score}   -   #{@players[1].score}", 0.0, 20.0, @width, 70.0, :title)
    text("#{@players[0].name}  (W / S)", 40.0, 20.0, 300.0, 30.0, :body, [0.45, 0.75, 1.0])
    text(@players[1].name, @width - 340.0, 20.0, 300.0, 30.0, :body, [1.0, 0.55, 0.45])
  end

  # Drawing: a filled rectangle, in game pixels (the screen is width x height). Colour is [r, g, b].
  def rect(x, y, w, h, color)
    Refugee.host("draw_rect", x, y, w, h, color[0], color[1], color[2])
  end

  # Drawing: text centred in a rectangle. size is :title or :body.
  def text(string, x, y, w, h, size = :body, color = [1.0, 1.0, 1.0])
    Refugee.host("draw_text", string, x, y, w, h, size.to_s, color[0], color[1], color[2])
  end

  private

  def serve(direction)
    @ball.x = @width / 2.0
    @ball.y = @height / 2.0
    angle = (rand - 0.5) * 0.7 # radians: a little up or down
    @ball.vx = Math.cos(angle) * START_SPEED * direction
    @ball.vy = Math.sin(angle) * START_SPEED
    @wait = SERVE_DELAY
    @players.each { |player| player.reset(self) }
  end

  def move_ball(dt)
    @ball.x += @ball.vx * dt
    @ball.y += @ball.vy * dt
    half = BALL_SIZE / 2.0

    # Top and bottom walls.
    if @ball.y < half
      @ball.y = half
      @ball.vy = @ball.vy.abs
    elsif @ball.y > @height - half
      @ball.y = @height - half
      @ball.vy = -@ball.vy.abs
    end

    @players.each { |player| bounce_off(player) }

    # A miss: the other player scores, and the ball is served toward the one who just scored.
    if @ball.x < -half
      @players[1].score_point
      serve(1)
    elsif @ball.x > @width + half
      @players[0].score_point
      serve(-1)
    end
  end

  # Where the ball hits the paddle decides its angle: the middle sends it straight, the ends steeply.
  def bounce_off(player)
    half = BALL_SIZE / 2.0
    return unless @ball.x + half > player.x && @ball.x - half < player.x + PlayerBase::WIDTH
    return unless @ball.y + half > player.y && @ball.y - half < player.y + PlayerBase::HEIGHT
    # Only when moving into the paddle, so one hit is not counted twice.
    return if player.side == :left && @ball.vx > 0
    return if player.side == :right && @ball.vx < 0

    offset = (@ball.y - player.center_y) / (PlayerBase::HEIGHT / 2.0)
    speed = [Math.sqrt(@ball.vx**2 + @ball.vy**2) * 1.06, MAX_SPEED].min
    angle = offset * 0.9
    direction = player.side == :left ? 1 : -1
    @ball.vx = Math.cos(angle) * speed * direction
    @ball.vy = Math.sin(angle) * speed
    @ball.x = player.side == :left ? player.x + PlayerBase::WIDTH + half : player.x - half
  end
end
