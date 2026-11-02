def weighted_average(states, weights):
    """
    states: список state_dict (тензоры на CPU)
    weights: список чисел, сумма равна 1 (доля данных каждого клиента)
    Возвращает усреднённый state_dict.
    Серверная часть FedAvg.
    """
    out = {}
    for key in states[0]:
        if states[0][key].is_floating_point():
            out[key] = sum(w * s[key] for w, s in zip(weights, states))
        else:                                   # целочисленные счётчики не усредняем
            out[key] = states[0][key].clone()
    return out