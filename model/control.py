from model.steady_state import C_A
from model.cooling import M_DOT_MAX

def feedforward_mass_flow(it_heat, temp_ref, temp_supply, m_dot_max=M_DOT_MAX):
    if temp_ref <= temp_supply:
        raise ValueError("Value error - temp_ref must be greater than temp_supply")
    m_dot = it_heat / (C_A * (temp_ref - temp_supply))
    if m_dot < 0:
        m_dot = 0
    elif m_dot > m_dot_max:
        m_dot = m_dot_max
    return m_dot
