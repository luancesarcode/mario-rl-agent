extends Node

const WIDTH := 84
# Fase do episódio (MARIO_RL_LEVEL, padrão 1-1). Subáreas como 1-1a e 1-2a contam como a mesma fase.
var level := "1-1"
var world_num := 1
var level_num := 1
var stage_prefix := "res://Scenes/Levels/SMB1/World1/1-1"
var axe_hit := false # fim do castelo: o jogo pausa ao tocar o machado, antes de virar LevelExit
const BUTTONS := ["move_right_0", "jump_0", "run_0", "move_left_0"]
const MASKS := [0, 1, 3, 7, 5, 8]
const TILE_SIZE := 16
const GRID_SIZE := Vector2i(16, 15)
const SOLID_LAYERS := 0b110 # Terrain and Blocks
var peer := StreamPeerTCP.new()
var ticks := 0
var started := false
var manual := false
var embed_size := Vector2i.ZERO
var window_sent := false
var stale_player := 0 # jogador do episódio que terminou, até a fase recarregar
var ignored_scene := ""
var pending_spawn = null
var spawn_air = null # [y, vx]: partida já em movimento; y nulo = sobre o chão encontrado pelo raio
var spawn_top := -2000.0 # altura de onde o raio procura o chão (abaixo do teto nas fases subterrâneas) # currículo de partida: x pedido no reinício, aplicado ao novo jogador

func _ready():
	if not OS.has_environment("MARIO_RL_PORT"):
		set_physics_process(false)
		return
	process_mode = Node.PROCESS_MODE_ALWAYS
	manual = OS.get_environment("MARIO_RL_MANUAL") == "1"
	if OS.has_environment("MARIO_RL_LEVEL"):
		level = OS.get_environment("MARIO_RL_LEVEL")
	set_level(level)
	if OS.get_environment("MARIO_RL_FAST") == "1":
		fast_mode()
	var dimensions := OS.get_environment("MARIO_RL_EMBED_SIZE").split(",", false)
	if dimensions.size() == 2:
		embed_size = Vector2i(int(dimensions[0]), int(dimensions[1]))
	peer.connect_to_host("127.0.0.1", int(OS.get_environment("MARIO_RL_PORT")))

func _physics_process(_delta):
	peer.poll()
	if peer.get_status() == StreamPeerTCP.STATUS_CONNECTING:
		return
	if peer.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		get_tree().quit()
		return
	if not window_sent and embed_size != Vector2i.ZERO:
		window_sent = true
		var handle := DisplayServer.window_get_native_handle(DisplayServer.WINDOW_HANDLE, get_window().get_window_id())
		if peer.put_data((str(handle) + "\n").to_utf8_buffer()) != OK:
			get_tree().quit()
			return
	var scene = get_tree().current_scene
	if OS.has_environment("MARIO_RL_SHOTS") and Engine.get_physics_frames() % 120 == 0:
		var p = get_tree().get_first_node_in_group("Players")
		print("MARIO_RL depuração: ", Engine.get_physics_frames(), " cena ", scene.scene_file_path if is_instance_valid(scene) else "-",
			" transição ", Global.transitioning_scene, " pausa ", get_tree().paused,
			" jogador ", (str(p.global_position) + " " + str(p.state_machine.get_state())) if is_instance_valid(p) else "-")
	if not is_instance_valid(scene) or Global.transitioning_scene:
		return
	if scene.has_method("go_to_menu") and scene.get("can_skip") == true:
		scene.go_to_menu()
		return
	if scene is TitleScreen and not started:
		started = true
		get_window().content_scale_mode = Window.CONTENT_SCALE_MODE_CANVAS_ITEMS
		get_window().oversampling = true
		if embed_size != Vector2i.ZERO:
			get_window().size = embed_size
		Global.current_campaign = "SMB1"
		Global.current_game_mode = Global.GameMode.CAMPAIGN
		Global.world_num = world_num
		Global.level_num = level_num
		Global.clear_saved_values()
		scene.start_game()
		if OS.get_environment("MARIO_RL_FAST") == "1":
			fast_mode() # As opções do jogo podem reaplicar o limite de FPS ao iniciar.
		return
	var path: String = scene.scene_file_path
	# O cano final da 1-2 (e das outras fases subterrâneas) leva à área externa com a bandeira,
	# que é uma cena à parte.
	if not path.begins_with(stage_prefix) and path != "res://Scenes/Levels/UndergroundExit.tscn":
		if path != ignored_scene:
			ignored_scene = path
			print("MARIO_RL cena ignorada: ", path)
		return
	var player = get_tree().get_first_node_in_group("Players")
	if not is_instance_valid(player) or not player.is_node_ready():
		return
	if stale_player != 0:
		if player.get_instance_id() == stale_player:
			return
		stale_player = 0
	if not player.has_meta("mario_rl_hooked"):
		player.set_meta("mario_rl_hooked", true)
		axe_hit = false
		for node in scene.find_children("*", "", true, false):
			if node.has_signal("axe_touched") and not node.is_connected("axe_touched", on_axe):
				node.connect("axe_touched", on_axe)
		if pending_spawn != null:
			place_player(player, float(pending_spawn))
			pending_spawn = null
	if get_tree().paused and not player.is_dead and not axe_hit:
		return
	ticks += 1
	if ticks % 4 != 0:
		return
	var frame := get_viewport().get_texture().get_image()
	if OS.has_environment("MARIO_RL_SHOTS"): # depuração: salva o quadro inteiro de cada decisão
		frame.save_png("%s/%06d-x%d-c%d.png" % [OS.get_environment("MARIO_RL_SHOTS"), Engine.get_physics_frames(), int(player.global_position.x), int(get_viewport().get_canvas_transform().affine_inverse().origin.x)])
	# Mantém a grade lógica usada pelo checkpoint antes de recortar a imagem.
	var logical_size := Vector2i(get_viewport().get_visible_rect().size)
	if frame.get_size() != logical_size:
		frame.resize(logical_size.x, logical_size.y, Image.INTERPOLATE_NEAREST)
	# Preserva o recorte superior usado nos checkpoints anteriores.
	var top := ceili(frame.get_height() * 0.23)
	frame = frame.get_region(Rect2i(0, top, frame.get_width(), frame.get_height()-top))
	frame.resize(WIDTH, WIDTH, Image.INTERPOLATE_BILINEAR)
	frame.convert(Image.FORMAT_L8)
	var observation := {"pixels": Marshalls.raw_to_base64(frame.get_data()), "x": player.global_position.x, "y": player.global_position.y,
		"dead": player.is_dead, "win": axe_hit or player.state_machine.get_state() in ["FlagPole", "LevelExit"], "stage": level, "scene": path.get_file().get_basename(), "time": Global.time, "buttons": pressed_mask()}
	if embed_size != Vector2i.ZERO:
		observation["grid"] = scene_grid(player)
	if peer.put_data((JSON.stringify(observation) + "\n").to_utf8_buffer()) != OK:
		get_tree().quit()
		return
	# Uma decisão por observação, mesmo durante uma atualização do otimizador.
	var size_bytes := peer.get_data(2)
	if size_bytes[0] != OK:
		get_tree().quit()
		return
	var length: int = size_bytes[1].decode_u16(0)
	var packet := peer.get_data(length)
	if packet[0] != OK:
		get_tree().quit()
		return
	var command = JSON.parse_string(packet[1].get_string_from_utf8())
	if command.has("reset"):
		spawn_top = float(command.get("spawn_top", -2000.0))
		spawn_air = command.get("spawn_air")
		if command.has("level"):
			set_level(str(command.level))
		restart_episode(player, command.get("spawn_x"))
		return
	if not manual:
		var mask: int = MASKS[int(command.action)]
		for i in BUTTONS.size():
			var pressed := bool(mask & (1 << i))
			if Input.is_action_pressed(BUTTONS[i]) != pressed:
				var event := InputEventAction.new()
				event.action = BUTTONS[i]
				event.pressed = pressed
				Input.parse_input_event(event)

# A fase vem de MARIO_RL_LEVEL ao abrir e pode mudar a cada reinício ("level" no comando):
# restart_episode recarrega a fase a partir de world_num/level_num, sem reabrir o jogo.
func set_level(name: String):
	level = name
	world_num = int(level.get_slice("-", 0))
	level_num = int(level.get_slice("-", 1))
	stage_prefix = "res://Scenes/Levels/SMB1/World%d/%s" % [world_num, level]

func on_axe():
	axe_hit = true

# Botões seguros agora, com os mesmos bits de MASKS (direita 1, pulo 2, corrida 4,
# esquerda 8). No modo jogar, permite gravar as decisões do jogador.
func pressed_mask() -> int:
	var mask := 0
	for i in BUTTONS.size():
		if Input.is_action_pressed(BUTTONS[i]):
			mask |= 1 << i
	return mask

# Novo episódio sem reabrir o jogo: usa o mesmo caminho do jogo para recomeçar a
# fase (reset_values limpa os checkpoints e aponta a fase inicial para o 1-1).
func restart_episode(player, spawn = null):
	stale_player = player.get_instance_id()
	pending_spawn = spawn
	ticks = 0
	for action in BUTTONS:
		if Input.is_action_pressed(action):
			var event := InputEventAction.new()
			event.action = action
			event.pressed = false
			Input.parse_input_event(event)
	get_tree().paused = false
	Global.death_load = false
	axe_hit = false
	Global.world_num = world_num
	Global.level_num = level_num
	Global.clear_saved_values()
	Global.player_power_states = "0000"
	Global.reset_values()
	Global.current_level.reload_level()

# Põe o jogador em pé sobre o primeiro chão firme a partir de x (procura até 24 blocos
# à direita). Sem chão por perto, fica na largada normal.
func place_player(player, start_x: float):
	if spawn_air != null and spawn_air[0] != null:
		player.global_position = Vector2(start_x, float(spawn_air[0]))
		player.velocity = Vector2(float(spawn_air[1]), 0)
		for node in get_tree().current_scene.find_children("*", "", true, false):
			if "camera_position" in node and "last_position" in node:
				node.camera_position.x = start_x
				node.camera_position.y = float(spawn_air[0])
				node.last_position = player.global_position
		return
	var space = player.get_world_2d().direct_space_state
	for i in 24:
		var x := start_x + i * TILE_SIZE
		var ground = null
		for offset in [-6.0, 0.0, 6.0]:
			var query := PhysicsRayQueryParameters2D.create(Vector2(x + offset, spawn_top), Vector2(x + offset, 2000), SOLID_LAYERS)
			var hit: Dictionary = space.intersect_ray(query)
			if hit.is_empty() or (ground != null and abs(hit.position.y - ground) > 1):
				ground = null
				break
			ground = hit.position.y
		if ground != null:
			player.global_position = Vector2(x, ground - 1)
			player.velocity = Vector2.ZERO
			if spawn_air != null: # partida em movimento sobre o chão encontrado
				player.velocity.x = float(spawn_air[1])
			# A câmera calcula a velocidade pela posição anterior: sem isto, o salto do
			# teleporte a joga muito à frente do jogador.
			for node in get_tree().current_scene.find_children("*", "", true, false):
				if "camera_position" in node and "last_position" in node:
					node.camera_position.x = x
					node.camera_position.y = ground - 1
					node.last_position = player.global_position
			return

# Com --fixed-fps 60, cada quadro avança um passo de física de 1/60 s sem esperar o
# relógio real. Sem limite de FPS nem VSync, o jogo roda o mais rápido possível.
func fast_mode():
	Engine.max_fps = 0
	DisplayServer.window_set_vsync_mode(DisplayServer.VSYNC_DISABLED)

func scene_grid(player: Player) -> String:
	var camera_origin := get_viewport().get_canvas_transform().affine_inverse().origin
	var origin := (camera_origin / TILE_SIZE).floor() * TILE_SIZE
	var space := player.get_world_2d().direct_space_state
	var query := PhysicsPointQueryParameters2D.new()
	query.collision_mask = SOLID_LAYERS
	var cells := PackedByteArray()
	cells.resize(GRID_SIZE.x * GRID_SIZE.y)
	cells.fill(48)
	for y in GRID_SIZE.y:
		for x in GRID_SIZE.x:
			query.position = origin + (Vector2(x, y) + Vector2(0.5, 0.5)) * TILE_SIZE
			if not space.intersect_point(query, 1).is_empty():
				cells[y * GRID_SIZE.x + x] = 49
	for enemy in get_tree().get_nodes_in_group("Enemies"):
		if enemy.is_visible_in_tree() and not enemy.is_queued_for_deletion():
			mark_actor(cells, origin, enemy.global_position, 50)
	mark_actor(cells, origin, player.global_position, 51)
	return cells.get_string_from_ascii()

func mark_actor(cells: PackedByteArray, origin: Vector2, feet: Vector2, value: int):
	var body_center := feet - Vector2(0, TILE_SIZE / 2)
	var cell := Vector2i(((body_center - origin) / TILE_SIZE).floor())
	if Rect2i(Vector2i.ZERO, GRID_SIZE).has_point(cell):
		cells[cell.y * GRID_SIZE.x + cell.x] = value
