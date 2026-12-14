"""Real Franka Panda episodes: policy control with immediate SpaceMouse takeover.

``server.py`` runs on the real-time control machine beside the arm and enforces every motion
limit; the other modules run inside the platform and only send 20 Hz end-effector targets.
"""
