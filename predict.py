

with open("model.bin", "wb") as f_out:
    pickle.dump((dv, model), f_out)
