import numpy as np
import math
import random
import matplotlib.pyplot as plt
import matplotlib.animation as animation


dt = 0.01
G = 100

def gravitation(positions,masses, num_bodies): 
    a = np.zeros_like(positions)
    for i in range(num_bodies):
        for j in range(num_bodies):
            if i == j:
                continue
            else:
                r = positions[j] - positions[i]
                epsilon = 1e-5
                distance = max(np.linalg.norm(r),epsilon)
                a[i] += r*G*masses[j]/distance**3
    return(a)
    
def Euler_update(a, dt, velocities, positions): 
    velocities += a * dt
    positions += velocities * dt
    return velocities, positions


def Verlet_update(a, dt, masses, velocities, positions, num_bodies):
    a_old = a
    positions = positions + velocities * dt + 1/2 * a_old * dt**2
    a_new = gravitation(positions, masses, num_bodies)
    velocities = velocities + 1/2 * dt * (a_old + a_new)
    return velocities, positions, a_new

def kinetic_potential(positions, num_bodies, masses, velocities):
    kinetic, potential = 0.0, 0.0 
    for i in range(num_bodies):
        kinetic += 0.5 * masses[i] * np.dot(velocities[i], velocities[i])
        for j in range(i+1, num_bodies):
            r = np.linalg.norm(positions[j] - positions[i])
            potential -= G*masses[i]*masses[j]/r
    return kinetic, potential

def center_of_mass(masses, positions, num_bodies):
    total_mass = np.sum(masses)
    weighted_sum = np.zeros(2)
    for i in range(num_bodies):
        weighted_sum += masses[i] * positions[i]
    return weighted_sum / total_mass


def main():
    style = input("Do you want Euler ('E') or Verlet ('V'): ")
    style = style.upper()
    mass1 = int(input("what is the mass of the 1st body: "))
    mass2 = int(input("what is the mass of the 2nd body: "))
    mass3 = int(input("what is the mass of the 3rd body: "))

    #create initial information
    positions = np.array([[0,0], [50,0], [25,50*np.sqrt(3)/2]], dtype = float)
    velocities = np.array([[0,0.5], [0,-0.5], [-0.5,0]], dtype = float)
    masses = np.array([mass1, mass2, mass3], dtype = float)
    num_bodies = len(masses)
    kin_history = []
    pot_history = []
    tot_history = []

    #create new sub-plot to graph Kinetic and Potential Energy
    fig = plt.figure(figsize=(12,5))
    ax = fig.add_subplot(121)      # motion
    axE = fig.add_subplot(122)     # energy

    line_K, = axE.plot([], [], label="Kinetic")
    line_U, = axE.plot([], [], label="Potential")
    line_E, = axE.plot([], [], label="Total")

    
    axE.set_xlabel("Time step")
    axE.set_ylabel("Energy")
    axE.legend()
    axE.grid(True)

    body1, = ax.plot([], [], marker='o',markersize = np.sqrt(mass1))
    body2, = ax.plot([], [], marker='o', markersize = np.sqrt(mass2))
    body3, = ax.plot([], [], marker='o', markersize = np.sqrt(mass3))
    com_marker, = ax.plot([],[], color = 'black', marker = 'o', markersize=2)
    bodies = [body1, body2, body3]

    ax.set_xlim(-200, 200)
    ax.set_ylim(-200, 200)
    ax.set_aspect('equal')

    history = [positions.copy()]
    trail_lines = [ax.plot([], [], linewidth=0.5, color ='black')[0] for _ in range(num_bodies)]
    a = gravitation(positions,masses, num_bodies)

    def animate(frame):
        nonlocal positions, velocities, masses, a
        if style == 'E':
            a = gravitation(positions,masses, num_bodies)
            velocities, positions = Euler_update(a, dt, velocities, positions)
        elif style == 'V':
            velocities, positions, a = Verlet_update(a, dt, masses, velocities, positions, num_bodies)
        com_pos = center_of_mass(masses, positions, num_bodies)
        com_marker.set_data([com_pos[0]], [com_pos[1]])

        K, U = kinetic_potential(positions, num_bodies, masses, velocities)
        kin_history.append(K)
        pot_history.append(U)
        tot_history.append(K+U)

        t = np.arange(len(kin_history))

        line_K.set_data(t, kin_history)
        line_U.set_data(t, pot_history)
        line_E.set_data(t, tot_history)

        axE.set_xlim(0,len(kin_history))
        all_energy = kin_history + pot_history
        axE.set_ylim(min(all_energy)*1.1, max(all_energy)*1.1)



        for i in range(num_bodies):
            bodies[i].set_data([positions[i,0]],[positions[i,1]])
        history.append(positions.copy())
        for i in range(num_bodies):
            x_trail = [pos[i,0] for pos in history]
            y_trail = [pos[i,1] for pos in history]
            trail_lines[i].set_data(x_trail,y_trail)
        return bodies + trail_lines + [com_marker,line_K,line_U,line_E]
    ani = animation.FuncAnimation(fig, animate, interval=50, blit=True,cache_frame_data=False)
    plt.show()





if __name__ == '__main__':
    main()


"""

positions = np.array([[random.randint(0,100),random.randint(0,100)], [random.randint(0,100),random.randint(0,100)], [random.randint(0,100),random.randint(0,100)]], dtype = float)

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import math

dt = 2.0
G = 1
p1 = np.array([0.0, 0.0])
p2 = np.array([100.0, 100.0])
p3 = np.array([50.0, 50.0])

v1 = np.array([0.0, 0.0])
v2 = np.array([0.0, 0.0])
p3 = np.array([0.0, 0.0])

def gravitation(p1, p2, mass1, mass2): 
    r12 = p2 - p1 
    distance = np.linalg.norm(r12) 
    unit_vec = r12/distance 
    force_mag = G * mass1 * mass2 / distance**2 
    force = force_mag * unit_vec 
    a1 = force / mass1 
    a2 = -force / mass2 
    return a1, a2
    
def update(p1, p2, v1, v2, a1, a2, mass1, mass2, dt): 
    v1 = v1 + a1 * dt
    v2 = v2 + a2 * dt
    p1 = p1 + v1 * dt
    p2 = p2 + v2 * dt
    return p1, v1, p2, v2


def main():
    fig = plt.figure(figsize=(10,5),facecolor='lightskyblue')
    ax = fig.add_subplot()
    mass1 = int(input("what is the mass of the 1st body: "))
    mass2 = int(input("what is the mass of the 2nd body: "))
    mass2 = int(input("what is the mass of the 3rd body: "))
    body1, = ax.plot([], [], marker='o',markersize = np.sqrt(mass1))
    body2, = ax.plot([], [], marker='o', markersize = np.sqrt(mass2))
    body3, = ax.plot([], [], marker='o', markersize = np.sqrt(mass3))

    ax.set_xlim(-200, 200)
    ax.set_ylim(-200, 200)
    ax.set_aspect('equal')




    def animate(frame):
        global p1, p2, v1, v2
        a1, a2 = gravitation(p1, p2, mass1, mass2)
        p1, v1, p2, v2 = update(p1, p2, v1, v2, a1, a2, mass1, mass2, dt)
        body1.set_data([p1[0]],[p1[1]])
        body2.set_data([p2[0]],[p2[1]])
        return body1, body2
    ani = animation.FuncAnimation(fig, animate, interval=50, blit=True,cache_frame_data=False)
    plt.show()





if __name__ == '__main__':
    main()

""" 