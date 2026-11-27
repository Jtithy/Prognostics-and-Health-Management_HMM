# Hidden Markov Model print states

def print_states(states):
    # Print the states in a readable format
    sstr = ""
    for i in range(len(states)):
        sstr = sstr + str(states[i])
        
    print(sstr)