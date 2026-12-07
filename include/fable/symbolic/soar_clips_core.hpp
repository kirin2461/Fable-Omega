#pragma once

#include "fable/genesis/genesis_pantheon.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace fable::symbolic {

// ============================================================================
// СИМВОЛИЧЕСКОЕ ЯДРО FABLE-OMEGA (SOAR + CLIPS Rete/LTMS + VSA Holographic Bridge на C++23)
// Реализует все 5 фундаментальных нейро-символьных теорий напрямую в памяти
// без медленного текстового перевода!
// ============================================================================

// Элемент рабочей памяти (WME в терминологии SOAR / Fact в терминологии CLIPS):
//   (subject ^attribute value)
struct WmeFact {
    std::uint64_t id = 0;
    std::string subject;
    std::string attribute;
    std::string value;
    bool retracted = false;

    // Logical Truth Maintenance (CLIPS logical dependencies): от каких WME зависит этот факт
    std::vector<std::uint64_t> justification_ids;
    // Связь с точным слотом в нейронном буфере SEEK Episodic Vault (Теория IV: LTMS-KV)
    std::optional<std::size_t> linked_episodic_slot;
};

// Паттерн условия правила CLIPS/SOAR: каждый терм либо константа ("ptr_a"), либо переменная ("?x")
struct RulePattern {
    std::string subject_pat;
    std::string attribute_pat;
    std::string value_pat;
};

enum class SoarPreferenceKind : std::uint8_t {
    None   = 0, // Обычное логическое следствие (утверждение нового факта в WME)
    Accept = 1, // Предложение допустимого оператора (+)
    Better = 2, // Бонус предпочтения оператору (> / =)
    Reject = 3, // Жёсткое деонтическое вето оператору/токену (- / ~) -> -infinity в логитах!
};

// Продукционное правило в сети CLIPS/SOAR (поддерживает произвольное число условий с Beta-Join переменных ?var,
// приоритет повестки salience, вывод новых логически зависимых фактов и предпочтения операторов SOAR!)
struct ProductionRule {
    std::string name;
    int salience = 0; // Приоритет в CLIPS Agenda (например, 1000 для аксиом безопасности памяти!)
    std::vector<RulePattern> lhs_conditions;

    // Правая часть (RHS): шаблон порождаемого факта или предпочтения оператора SOAR
    RulePattern rhs_assert;
    SoarPreferenceKind pref_kind = SoarPreferenceKind::None;
    std::optional<std::size_t> target_token_id = std::nullopt; // Если правило управляет конкретным токеном/оператором словаря
    float preference_weight = 2.5f;
    bool is_learned_soar_chunk = false;         // Скомпилировано автоматически механизмом SOAR Chunking!
};

using VarBindingMap = std::unordered_map<std::string, std::string>;

// ----------------------------------------------------------------------------
// Теория I: Голографический VSA-мост Уолша–Адамара (Symbol <-> Vector R^d без текста!)
// Связывает роль и заполнитель через ортогональную свёрточную алгебру в частотной области FWHT
// ----------------------------------------------------------------------------
class HolographicVsaBridge {
public:
    // Детерминированно хеширует строковый символ в псевдо-ортогональный биполярный гипервектор {-1/√d, +1/√d}
    [[nodiscard]] static std::vector<float> encode_atomic_symbol(std::string_view symbol, std::size_t dim) {
        std::vector<float> vec(dim, 0.0f);
        std::uint64_t seed = 14695981039346656037ULL;
        for (unsigned char c : symbol) {
            seed ^= static_cast<std::uint64_t>(c);
            seed *= 1099511628211ULL;
        }
        const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
        for (std::size_t i = 0; i < dim; ++i) {
            // SplitMix64 шаг генерации ортогональных знаков
            seed += 0x9e3779b97f4a7c15ULL;
            std::uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z = z ^ (z >> 31);
            vec[i] = (z & 1ULL) ? scale : -scale;
        }
        return vec;
    }

    // Связывает триплет WME (subj ^attr val) в единый голографический вектор размерности dim (степень двойки)
    // через преобразование Уолша–Адамара (совместимо с нашим квантователем #8 HBGQ!)
    [[nodiscard]] static std::vector<float> bind_fact_to_vector(const WmeFact& fact, std::size_t dim) {
        auto s_vec = encode_atomic_symbol("S:" + fact.subject, dim);
        auto a_vec = encode_atomic_symbol("A:" + fact.attribute, dim);
        auto v_vec = encode_atomic_symbol("V:" + fact.value, dim);

        genesis::HadamardDualGridQuantizer::fwht_inplace_normalized(s_vec);
        genesis::HadamardDualGridQuantizer::fwht_inplace_normalized(a_vec);
        genesis::HadamardDualGridQuantizer::fwht_inplace_normalized(v_vec);

        std::vector<float> bound(dim, 0.0f);
        const float norm_fix = static_cast<float>(dim);
        for (std::size_t i = 0; i < dim; ++i) {
            bound[i] = s_vec[i] * a_vec[i] * v_vec[i] * norm_fix;
        }
        genesis::HadamardDualGridQuantizer::fwht_inplace_normalized(bound);
        return bound;
    }
};

// ----------------------------------------------------------------------------
// Теории I и IV: Движок CLIPS Rete (Beta-Join унификация + Salience Agenda) + LTMS-KV
// ----------------------------------------------------------------------------
struct RetractionCascadeReport {
    std::vector<std::uint64_t> retracted_fact_ids;
    std::vector<std::size_t> invalidated_episodic_slots;
};

class ClipsReteLtmsEngine {
public:
    std::uint64_t assert_fact(
        std::string subject,
        std::string attribute,
        std::string value,
        std::vector<std::uint64_t> justifications = {},
        std::optional<std::size_t> episodic_slot = std::nullopt
    ) {
        // Проверка на дубликат среди активных фактов
        for (const auto& f : facts_) {
            if (!f.retracted && f.subject == subject && f.attribute == attribute && f.value == value) {
                return f.id;
            }
        }
        const std::uint64_t new_id = next_fact_id_++;
        facts_.push_back(WmeFact{
            .id = new_id,
            .subject = std::move(subject),
            .attribute = std::move(attribute),
            .value = std::move(value),
            .retracted = false,
            .justification_ids = std::move(justifications),
            .linked_episodic_slot = episodic_slot,
        });
        return new_id;
    }

    void add_rule(ProductionRule rule) {
        rules_.push_back(std::move(rule));
        // Сортируем повестку правил по убыванию приоритета CLIPS salience!
        std::sort(rules_.begin(), rules_.end(), [](const ProductionRule& a, const ProductionRule& b) {
            return a.salience > b.salience;
        });
    }

    // Прямой вывод (Forward Chaining) с реляционным Beta-Join переменных (?x, ?y, ?z) до неподвижной точки!
    std::size_t run_agenda_to_fixpoint(std::size_t max_cycles = 64) {
        std::size_t total_firings = 0;
        for (std::size_t cycle = 0; cycle < max_cycles; ++cycle) {
            bool changed = false;
            for (const auto& rule : rules_) {
                if (rule.lhs_conditions.empty()) continue;

                std::vector<std::pair<VarBindingMap, std::vector<std::uint64_t>>> matches;
                VarBindingMap init_env;
                std::vector<std::uint64_t> init_supp;
                beta_join_recursive(rule.lhs_conditions, 0, init_env, init_supp, matches);

                for (const auto& [env, supporters] : matches) {
                    const std::string rhs_s = substitute_term(rule.rhs_assert.subject_pat, env);
                    const std::string rhs_a = substitute_term(rule.rhs_assert.attribute_pat, env);
                    const std::string rhs_v = substitute_term(rule.rhs_assert.value_pat, env);

                    if (!has_active_fact(rhs_s, rhs_a, rhs_v)) {
                        (void)assert_fact(rhs_s, rhs_a, rhs_v, supporters);
                        ++total_firings;
                        changed = true;
                    }
                }
            }
            if (!changed) break;
        }
        return total_firings;
    }

    // ТЕОРИЯ IV (LTMS-KV): Каскадный отзыв опровергнутой посылки + очистка всех её следствий и слотов KV-кэша!
    RetractionCascadeReport retract_fact_cascade(std::uint64_t root_fact_id) {
        RetractionCascadeReport report;
        std::vector<std::uint64_t> queue{root_fact_id};
        std::unordered_set<std::uint64_t> visited{root_fact_id};

        while (!queue.empty()) {
            const std::uint64_t cur_id = queue.back();
            queue.pop_back();

            for (auto& f : facts_) {
                if (f.id == cur_id && !f.retracted) {
                    f.retracted = true;
                    report.retracted_fact_ids.push_back(f.id);
                    if (f.linked_episodic_slot.has_value()) {
                        report.invalidated_episodic_slots.push_back(*f.linked_episodic_slot);
                    }
                }
            }

            // Ищем все выведенные факты, чьё обоснование (justification) опиралось на отозванный факт!
            for (const auto& f : facts_) {
                if (!f.retracted && !visited.contains(f.id)) {
                    for (std::uint64_t sup_id : f.justification_ids) {
                        if (sup_id == cur_id) {
                            visited.insert(f.id);
                            queue.push_back(f.id);
                            break;
                        }
                    }
                }
            }
        }
        return report;
    }

    // Анти-Хеббовское стирание ложного воспоминания из линейной матрицы S_t [dim, dim] (Теория IV)
    static void anti_hebbian_erase_linear_state(
        std::span<float> state_matrix,
        std::span<const float> false_key_norm,
        std::span<const float> false_value,
        std::size_t dim,
        float erase_gain = 1.0f
    ) noexcept {
        for (std::size_t i = 0; i < dim; ++i) {
            float* row = state_matrix.data() + i * dim;
            for (std::size_t j = 0; j < dim; ++j) {
                row[j] -= erase_gain * false_value[i] * false_key_norm[j];
            }
        }
    }

    [[nodiscard]] bool has_active_fact(std::string_view s, std::string_view a, std::string_view v) const {
        for (const auto& f : facts_) {
            if (!f.retracted && f.subject == s && f.attribute == a && f.value == v) return true;
        }
        return false;
    }

    [[nodiscard]] std::size_t active_fact_count() const noexcept {
        std::size_t cnt = 0;
        for (const auto& f : facts_) {
            if (!f.retracted) ++cnt;
        }
        return cnt;
    }

    [[nodiscard]] const std::vector<WmeFact>& all_facts() const noexcept { return facts_; }
    [[nodiscard]] const std::vector<ProductionRule>& rules() const noexcept { return rules_; }

    // Возвращает все активные срабатывания правил, управляющих предпочтениями операторов/токенов SOAR
    [[nodiscard]] std::vector<const ProductionRule*> matched_preference_rules() const {
        std::vector<const ProductionRule*> active_prefs;
        for (const auto& rule : rules_) {
            if (rule.pref_kind == SoarPreferenceKind::None) continue;
            std::vector<std::pair<VarBindingMap, std::vector<std::uint64_t>>> matches;
            VarBindingMap env;
            std::vector<std::uint64_t> supp;
            beta_join_recursive(rule.lhs_conditions, 0, env, supp, matches);
            if (!matches.empty()) {
                active_prefs.push_back(&rule);
            }
        }
        return active_prefs;
    }

private:
    [[nodiscard]] static bool is_variable(std::string_view pat) noexcept {
        return !pat.empty() && pat[0] == '?';
    }

    [[nodiscard]] static bool match_term(std::string_view pat, const std::string& val, VarBindingMap& env) {
        if (!is_variable(pat)) {
            return pat == val;
        }
        const std::string key(pat);
        auto it = env.find(key);
        if (it == env.end()) {
            env.emplace(key, val);
            return true;
        }
        return it->second == val;
    }

    [[nodiscard]] static std::string substitute_term(const std::string& pat, const VarBindingMap& env) {
        if (!is_variable(pat)) return pat;
        auto it = env.find(pat);
        return (it != env.end()) ? it->second : pat;
    }

    void beta_join_recursive(
        const std::vector<RulePattern>& conds,
        std::size_t idx,
        const VarBindingMap& current_env,
        const std::vector<std::uint64_t>& current_supporters,
        std::vector<std::pair<VarBindingMap, std::vector<std::uint64_t>>>& out_matches
    ) const {
        if (idx == conds.size()) {
            out_matches.emplace_back(current_env, current_supporters);
            return;
        }
        const RulePattern& pat = conds[idx];
        for (const auto& f : facts_) {
            if (f.retracted) continue;
            VarBindingMap next_env = current_env;
            if (match_term(pat.subject_pat, f.subject, next_env) &&
                match_term(pat.attribute_pat, f.attribute, next_env) &&
                match_term(pat.value_pat, f.value, next_env)) {
                auto next_supp = current_supporters;
                next_supp.push_back(f.id);
                beta_join_recursive(conds, idx + 1, next_env, next_supp, out_matches);
            }
        }
    }

    std::uint64_t next_fact_id_ = 1;
    std::vector<WmeFact> facts_;
    std::vector<ProductionRule> rules_;
};

// ----------------------------------------------------------------------------
// Теории II, III и V: Цикл решений SOAR (4 типа тупиков Impasse + Deductive Chunker
// + Деонтический Щит Логитов)
// ----------------------------------------------------------------------------
enum class SoarImpasseKind : std::uint8_t {
    None              = 0, // Решение однозначно и безопасно
    TieImpasse        = 1, // Ничья операторов (плоский пик логитов) -> запускаем #10 BSMR / #3 ELMP!
    ConflictImpasse   = 2, // Конфликт лидера нейросети с правилом предпочтения SOAR/CLIPS!
    ConstraintFailure = 3, // Лидер нейросети заблокирован деонтическим вето Reject!
    OperatorNoChange  = 4, // Дефицит знаний (все логиты слабые) -> вызываем Tool Search!
};

struct SoarDecisionReport {
    SoarImpasseKind impasse = SoarImpasseKind::None;
    std::size_t neural_top1_token = 0;
    std::size_t final_selected_token = 0;
    std::size_t rejected_tokens_count = 0;
};

class SoarCognitiveGovernor {
public:
    // ТЕОРИЯ II + ТЕОРИЯ V: Диагностирует тип тупика SOAR и накладывает Деонтический Щит на логиты!
    static SoarDecisionReport evaluate_and_shield_logits(
        std::span<float> logits,
        const ClipsReteLtmsEngine& clips_engine,
        float tie_margin_threshold = 1.2f,
        float min_competence_logit = -0.5f
    ) {
        if (logits.empty()) return {};

        // 1. Находим исходного фаворита чистой нейросети до вмешательства символов
        std::size_t raw_top1 = 0;
        float raw_max = logits[0];
        for (std::size_t i = 1; i < logits.size(); ++i) {
            if (logits[i] > raw_max) {
                raw_max = logits[i];
                raw_top1 = i;
            }
        }

        const auto active_prefs = clips_engine.matched_preference_rules();
        bool raw_top1_rejected = false;
        bool has_better_override = false;
        std::size_t rejected_cnt = 0;

        // 2. Применяем Деонтический Щит (Reject -> -inf) и предпочтения SOAR (Better -> +weight)
        for (const ProductionRule* r : active_prefs) {
            if (!r->target_token_id.has_value() || *r->target_token_id >= logits.size()) continue;
            const std::size_t tid = *r->target_token_id;
            if (r->pref_kind == SoarPreferenceKind::Reject) {
                logits[tid] = -std::numeric_limits<float>::infinity();
                ++rejected_cnt;
                if (tid == raw_top1) raw_top1_rejected = true;
            } else if (r->pref_kind == SoarPreferenceKind::Better || r->pref_kind == SoarPreferenceKind::Accept) {
                logits[tid] += r->preference_weight;
                if (tid != raw_top1) has_better_override = true;
            }
        }

        // 3. Оцениваем новый спектр логитов после применения правил
        std::size_t final_top1 = 0;
        float top1_val = -std::numeric_limits<float>::infinity();
        float top2_val = -std::numeric_limits<float>::infinity();

        for (std::size_t i = 0; i < logits.size(); ++i) {
            if (logits[i] > top1_val) {
                top2_val = top1_val;
                top1_val = logits[i];
                final_top1 = i;
            } else if (logits[i] > top2_val) {
                top2_val = logits[i];
            }
        }

        SoarImpasseKind impasse = SoarImpasseKind::None;
        if (!std::isfinite(top1_val) || raw_top1_rejected) {
            impasse = SoarImpasseKind::ConstraintFailure;
        } else if (top1_val < min_competence_logit) {
            impasse = SoarImpasseKind::OperatorNoChange;
        } else if (has_better_override && final_top1 != raw_top1) {
            impasse = SoarImpasseKind::ConflictImpasse;
        } else if ((top1_val - top2_val) < tie_margin_threshold) {
            impasse = SoarImpasseKind::TieImpasse;
        }

        return SoarDecisionReport{
            .impasse = impasse,
            .neural_top1_token = raw_top1,
            .final_selected_token = final_top1,
            .rejected_tokens_count = rejected_cnt,
        };
    }

    // ТЕОРИЯ III (SOAR Deductive Chunking с обобщением констант в переменные ?var):
    // Когда тупик Tie/Conflict разрешён в подсостоянии (например через BSMR lookahead) и выбран победитель
    // winning_token_id, проходит по опорным фактам контекста, абстрагирует общую сущность в переменную '?obj'
    // и компилирует новое правило прямо в сеть CLIPS Rete! В следующий раз тупика НЕ БУДЕТ!
    static ProductionRule compile_soar_chunk(
        ClipsReteLtmsEngine& clips_engine,
        std::string chunk_name,
        std::span<const WmeFact> supporting_superstate_facts,
        std::size_t winning_token_id,
        float learned_preference_boost = 4.0f
    ) {
        ProductionRule chunk;
        chunk.name = std::move(chunk_name);
        chunk.salience = 500;
        chunk.pref_kind = SoarPreferenceKind::Better;
        chunk.target_token_id = winning_token_id;
        chunk.preference_weight = learned_preference_boost;
        chunk.is_learned_soar_chunk = true;

        // Обобщаем субъект первого опорного факта в переменную ?target_entity (Variabilization в SOAR!)
        std::string generalized_subject = supporting_superstate_facts.empty()
                                              ? ""
                                              : supporting_superstate_facts[0].subject;

        for (const auto& f : supporting_superstate_facts) {
            chunk.lhs_conditions.push_back(RulePattern{
                .subject_pat   = (f.subject == generalized_subject && !generalized_subject.empty()) ? "?entity" : f.subject,
                .attribute_pat = f.attribute,
                .value_pat     = (f.value == generalized_subject && !generalized_subject.empty()) ? "?entity" : f.value,
            });
        }

        chunk.rhs_assert = RulePattern{
            .subject_pat = "?entity",
            .attribute_pat = "soar_chunk_preferred_token",
            .value_pat = std::to_string(winning_token_id),
        };

        clips_engine.add_rule(chunk);
        return chunk;
    }
};

} // namespace fable::symbolic
