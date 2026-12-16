# ACT

Use LeRobot's built-in ACT policy. The single-task and multi-task directories each provide a `configs/act.json` file. The model predicts `chunk_size` actions per inference call and executes `n_action_steps` of them before the next call. ACT produces 31-dimensional actions for one hand or 62-dimensional actions for both hands, depending on the selected dataset view.
