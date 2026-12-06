# Equation of motion: wxai_compliant

Model: [`trossen_arm_mujoco/assets/wxai/wxai_compliant.xml`](../trossen_arm_mujoco/assets/wxai/wxai_compliant.xml).
The two gripper carriages are tied together by an equality constraint and driven by the single
`left_gripper` actuator, so they are represented here by one coordinate $s$ (the displacement of each carriage,
gripper opening $w \approx 2s$).

$$(M(q)+A)\,\ddot q + C(q,\dot q)\,\dot q + g(q) = \tau_{\text{act}} + \tau_{\text{pass}} + \tau_{\text{fl}} + \tau_{\text{lim}} + \textstyle\sum_c J_c^T f_c$$

This is Newton's $F = ma$ written for a whole robot instead of a single particle:

$$\underbrace{(M(q)+A)\,\ddot q}_{\text{mass}\times\text{acceleration}} + \underbrace{C(q,\dot q)\,\dot q + g(q)}_{\text{forces the motion creates by itself}} = \underbrace{\tau_{\text{act}} + \tau_{\text{pass}} + \tau_{\text{fl}} + \tau_{\text{lim}} + \textstyle\sum_c J_c^T f_c}_{\text{everything else pushing on the robot}}$$

The left side describes the robot's own body: its inertia and weight. The right side lists everything acting on
it: motors, springs, friction, joint stops and contact.

---

## 0. The state: $q,\ \dot q,\ \ddot q$

$q = [q_0,\dots,q_5,\ s,\ \varphi]^T$ has 8 numbers that fully describe the robot's pose:

- 6 arm joint angles $q_0,\dots,q_5$ (rad)
- the gripper coordinate $s$ (m)
- the angle $\varphi$ of the compliant fingertip (rad)

$\dot q$ and $\ddot q$ are their velocities and accelerations. Each row of the equation is
"force = mass × acceleration" for one of these 8 coordinates. Rows for hinges are in N·m and the row for $s$ is in N.

## 1. Mass matrix $M(q)$

This is the robot's inertia as seen from the joints, computed from each link's mass and rotational inertia.

- **It depends on pose.** Spinning the base ($q_0$) is harder with the arm stretched out than with it folded in,
  just like a figure skater pulling in their arms.
- **The diagonal entries** are how hard each joint is to accelerate on its own.
- **The off-diagonal entries** are coupling: accelerating one joint pushes on the others. For example, swinging
  the shoulder makes the wrist want to move.
- It is always symmetric and positive definite, which means it takes force to accelerate anything.
- A detail specific to this robot: the two carriages move in opposite directions and have nearly equal masses
  (0.081 kg each side). Opening the gripper therefore barely shakes the arm.

## 2. Armature $A$

This term is extra inertia from the motors. The motor rotor spins through a gearbox with ratio $N$, so the joint
feels an inertia of about $J_{\text{rotor}} N^2$. That inertia is constant and appears only on the diagonal:

$$A = \mathrm{diag}(0.032,\ 0.032,\ 0.032,\ 0.0018,\ 0.0018,\ 0.0018,\ 0.2,\ 0)$$

- 0.032 kg·m² on the big joints
- 0.0018 kg·m² on the wrist joints
- 0.2 kg on the gripper (0.1 per carriage)

These values are not small. The 0.032 on the big joints is larger than the 0.018 kg·m² inertia of link 2
itself, so for some joints the motors dominate the inertia.

## 3. Coriolis and centrifugal term $C(q,\dot q)\,\dot q$

These are velocity-dependent forces that appear because the links rotate.

- Centrifugal: a spinning base flings the arm outward.
- Coriolis: moving one joint while another rotates creates sideways forces.
- The term grows with velocity squared and is exactly zero when the robot is at rest. It matters for fast
  motions and can be ignored for slow ones.

## 4. Gravity $g(q)$

This is the torque each joint needs just to hold the robot's weight. It depends on pose; for example, a
horizontal arm loads the shoulder the most.

In this model it is almost entirely cancelled. The real Trossen controller compensates gravity, so the
simulation does the same (`gravcomp`) for every body except the two right-finger pieces. Only about 28 g of
uncompensated weight remains.

## 5. Actuator torques $\tau_{\text{act}}$

The robot has 7 motors for 8 coordinates; the fingertip $\varphi$ has no motor:

$$\tau_{\text{act}} = [\,\tau_0,\ \tau_1,\ \tau_2,\ \tau_3,\ \tau_4,\ \tau_5,\ \tau_s,\ 0\,]^T$$

The motors are position-controlled. Each one acts like a virtual spring and damper pulling the joint toward its
commanded position $u_i$:

$$\tau_i = \text{clip}\big(k_{p,i}(u_i - q_i) - k_{v,i}\,\dot q_i,\ \pm F_i\big), \qquad i \in \{0,\dots,5,\ s\}$$

- $k_p$ is the spring: a bigger error gives a bigger push.
- $k_v$ is the damper: it resists speed so the joint doesn't oscillate.
- The clip is motor saturation, which can't exceed 27 N·m on the big joints, 7 N·m on the wrist joints, or
  400 N on the gripper.

| $i$     | $k_p$ | $k_v$ | $F_i$  |
|---------|-------|-------|--------|
| 0, 1, 2 | 200   | 10    | 27 N·m |
| 3       | 100   | 5     | 7 N·m  |
| 4, 5    | 50    | 5     | 7 N·m  |
| $s$     | 1000  | 50    | 400 N  |

One motor drives the gripper, so a single command $u_g \in [-0.002,\ 0.0156]$ m sets the opening $s$.

## 6. Passive torque $\tau_{\text{pass}}$

This term exists only on the compliant fingertip $\varphi$, which has a built-in torsional spring and damper:

$$\tau_{\text{pass},\varphi} = -0.0036\,\varphi - 0.01\,\dot\varphi$$

This is what makes the gripper compliant: the fingertip bends when it presses on something and springs back
afterward. The damping is large compared with the spring and the fingertip's tiny inertia, so the fingertip
creeps back rather than bouncing back. It is roughly first-order with a time constant of $b/k \approx 2.8$ s.

## 7. Friction loss $\tau_{\text{fl}}$

This is dry (Coulomb) friction in the joints. It always opposes motion, with magnitude up to 0.1 N·m per arm joint
and 0.2 N on the gripper (two slides × 0.1 N). Unlike damping, it does not grow with speed, and it causes
stiction: a small push won't move the joint at all.

## 8. Joint limits $\tau_{\text{lim}}$

These are hard stops at the ends of each joint's range, such as the shoulder's $[0, \pi]$ or the gripper's
$[-2, 44]$ mm. The term is zero until a joint reaches its limit, then it pushes back only as hard as needed to stop
it there. It acts in one direction only, like a wall.

## 9. Contact forces $\sum_c J_c^T f_c$

These are forces from touching things: the fingers squeezing the sheet, or the gripper hitting the table.

- $f_c$ is the force at a contact point, in N. It has a normal "push" part and a tangential friction part.
- $J_c$ (the contact Jacobian) converts joint velocities into the velocity of the contact point.
- $J_c^T$ goes the other way: it converts the force at the contact point into torque at every joint. This is the
  principle of virtual work.

The same contact force therefore produces a large torque at the shoulder because of its long lever arm and a small
one at the wrist. On the gripper row $s$, the forces from the two fingers add up, which is how grip force appears
in the equation.

---

## Summary

| Term                   | Physical meaning            | Depends on              | In this robot                       |
|------------------------|-----------------------------|-------------------------|-------------------------------------|
| $M(q)\ddot q$          | link inertia                | pose                    | coupled; gripper ≈ decoupled from arm |
| $A\ddot q$             | motor/gearbox inertia       | constant                | 0.032 / 0.0018 / 0.2                |
| $C\dot q$              | Coriolis + centrifugal      | pose, velocity²         | only matters when fast              |
| $g(q)$                 | weight                      | pose                    | only ~28 g of finger left           |
| $\tau_{\text{act}}$    | position servos (PD)        | command, pose, velocity | saturates at 27 / 7 N·m, 400 N      |
| $\tau_{\text{pass}}$   | fingertip spring + damper   | $\varphi,\dot\varphi$   | the "compliant" part                |
| $\tau_{\text{fl}}$     | dry joint friction          | direction of motion     | ≤ 0.1 (0.2 on gripper)              |
| $\tau_{\text{lim}}$    | joint stops                 | only at range edge      | one-sided                           |
| $\sum J_c^T f_c$       | contact with the world      | contacts present        | grip force on the sheet             |

The first five terms have formulas you can write down. The last three (friction, limits and contact) are not
formulas: MuJoCo's constraint solver computes them at every time step, because they switch on and off depending on
what's happening.
