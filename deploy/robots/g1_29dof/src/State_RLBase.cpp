#include "FSM/State_RLBase.h"
#include "unitree_articulation.h"
#include "isaaclab/envs/mdp/observations/observations.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"
#include <unordered_map>
#include <vector>
#include <cmath>
#include <algorithm>
#include <filesystem>

static std::vector<std::vector<std::vector<float>>> g_refclips;
static float g_reffps = 30.f;
static std::vector<float> current_command()
{
    // Define each command with their correlated key.
    static std::unordered_map <std::string, std::vector<float>> key_commands = {
        // Forward command.
        {
            "w",
            {
                1.0f,
                0.0f,
                0.0f
            },
        },
        // Backward command.
        {
            "s",
            {
                -1.0f,
                0.0f,
                0.0f
            },
        },
        // Left side-step command.
        {
            "a",
            {
                0.0f,
                1.0f,
                0.0f
            }
        },
        // Right side-step command.
        {
            "d",
            {
                0.0f,
                -1.0f,
                0.0f
            }
        },
        // Left turn command.
        {
            "q",
            {
                0.0f,
                0.0f,
                1.0f
            }
        },
        // Right turn command.
        {
            "e",
            {
                0.0f,
                0.0f,
                -1.0f
            }
        }
    };
    // Return an empty command when no keyboard state is given.
    if(!FSMState::keyboard)
    {
        return{
            0.0f, 0.0f, 0.0f
        };
    }
    // Collect given key
    std::string key = FSMState::keyboard->key();
    // Change the key 
    auto k_cmd = key_commands.find(key);
    // If the key is not defined in key commands.
    if(k_cmd != key_commands.end())
    {
        return k_cmd->second;
    }
    return {0.0f, 0.0f, 0.0f};
}

static std::vector<float> joystick_command(isaaclab::ManagerBasedRLEnv* env)
{
    auto & js = env->robot->data.joystick;
    auto r = env->cfg["commands"]["base_velocity"]["ranges"];
    std::vector<float> c(3);
    c[0] = std::clamp(js->ly(), r["lin_vel_x"][0].as<float>(), r["lin_vel_x"][1].as<float>());
    c[1] = std::clamp(-js->lx(), r["lin_vel_y"][0].as<float>(), r["lin_vel_y"][1].as<float>());
    c[2] = std::clamp(-js->rx(), r["ang_vel_z"][0].as<float>(), r["ang_vel_z"][1].as<float>());
    return c;
}

struct WalkRef
{
    // Define all variables required for stating a walking reference.
    bool loaded = false;
    std::vector<int> mode_clip;
    std::vector<float> durs, speeds, stop_phases, priority, min_cmd;
    float stand_thr = 0.1f;
    float gait_period = 0.8f;
    std::vector<std::vector<std::vector<float>>> clips;
    long last_step = -1;
    int mode = 0;
    int hold = 0;
    int last_clip = -1;
    float accum = 0.0f;
    float phase = 0.0f;
    bool stopping = false;
    float stop_t = 0.0f;
    int still_steps = 0;
    bool has_moved = false;
    std::vector<float> cmd = {0.0f, 0.0f, 0.0f};
    std::vector<float> pose;
};

static WalkRef walk_ref;
static const int MODE_LUT[3][2] = {{1, 2}, {3, 4}, {5, 6}};

void walk_reset(int hold)
{
    // Reset all walking variables.
    walk_ref.last_step = -1;
    walk_ref.mode = 0;
    walk_ref.last_clip = -1;
    walk_ref.accum = 0.0f;
    walk_ref.phase = 0.0f;
    walk_ref.stopping = false;
    walk_ref.stop_t = 0.0f;
    walk_ref.still_steps = 0;
    walk_ref.has_moved = false;
    walk_ref.hold = hold;
}

static void walk_update(isaaclab::ManagerBasedRLEnv* env)
{
    auto & w = walk_ref;
    if(!w.loaded)
        {
            const auto & d0 = env->robot->data.default_joint_pos;
            w.pose.assign(d0.data(), d0.data() + d0.size());
            w.cmd = {0.0f, 0.0f, 0.0f};
            w.mode = 0;
            return;
        }
    const long step = env->episode_length;
    // Stop if we reach the final step.
    if(step == w.last_step)
    {
        return;
    }
    w.last_step = step;

    const float step_dt = env->step_dt;
    auto raw = current_command();
    if(raw[0] == 0.0f && raw[1] == 0.0f && raw[2] == 0.0f)
    {
        raw = joystick_command(env);
    }
    if(std::fabs(raw[0]) + std::fabs(raw[1]) + std::fabs(raw[2]) < 0.05f && w.hold > 0)
    {
        raw = {0.12f, 0.0f, 0.0f};
        w.hold--;
    }
    else
    {
        w.hold = 0;
    }
    const float norm = std::sqrt(
        raw[0]*raw[0] + raw[1]*raw[1] + raw[2]*raw[2]
    );
    const bool standing = norm < w.stand_thr;
    int ax = 0;
    float best = -1.0f;
    for(int i=0; i<3; ++i)
    {
        const float s = std::fabs(raw[i]) * w.priority[i];
        if(s>best)
        {
            best = s;
            ax = i;
        }
    }
    const float dom = raw[ax];
    w.cmd = {
        0.0f,
        0.0f,
        0.0f
    };
    w.cmd[ax] = dom;
    const bool still = std::fabs(dom) < 0.1f;
    w.still_steps = still ? w.still_steps + 1 : 0;
    w.has_moved = w.has_moved || !still;
    int mode = MODE_LUT[ax][dom < 0.0f ? 1 : 0];
    int clip = w.mode_clip[mode];
    bool animate = std::fabs(dom) > w.min_cmd[ax] && !standing && clip >= 0;

    // Hold clip for a wind-down.
    if(animate)
    {
        w.stopping = false;
    }
    else if(w.mode != 0 && !w.stopping)
    {
        w.stopping = true;
        w.stop_t = 0.0f;
    }
    if(w.stopping)
    {
        w.stop_t += step_dt;
        float a = std::fmod(w.phase - w.stop_phases[w.last_clip] + 0.5f, 1.0f);
        if(a < 0.0f) a += 1.0f;
        const float d = a - 0.5f;
        if(std::fabs(d) < 0.03f || w.stop_t > 2.0f)
        {
            w.stopping = false;
            w.hold = 20;
        }
    }
    if(w.stopping)
    {
        mode = w.mode;
        clip = w.last_clip;
        animate = true;
    }
    else if(!animate)
    {
        mode = 0;
    }
    if(mode != w.mode)
    {
        w.accum = 0.0f;
    }
    w.mode = mode;
    if(!animate)
    {
        w.accum = 0.0f;
        w.phase = 0.0f;
        const auto & d0 = env->robot->data.default_joint_pos;
        w.pose.assign(d0.data(), d0.data() + d0.size());
        return;
    }
    w.last_clip = clip;
    float ratio = 1.0f;
    if(!w.stopping)
    {
        ratio = std::clamp(
            std::fabs(dom) / std::max(
                w.speeds[clip],
                1e-3f
            ),
            0.5f,
            1.5f
        );
    }
    w.accum += step_dt / w.durs[clip] * ratio;
    w.phase = std::fmod(w.accum, 1.0f);
    const auto & c = w.clips[clip];
    w.pose = c[(int)(w.phase * (c.size() - 1))];
}

namespace isaaclab
{

REGISTER_OBSERVATION(walking_velocity_commands)
{
    walk_update(env);
    env->still_steps = walk_ref.still_steps;
    return walk_ref.cmd;
}

REGISTER_OBSERVATION(motion_mode)
{
    walk_update(env);
    std::vector<float> out(7, 0.0f);
    out[walk_ref.mode] = 1.0f;
    return out;
}

REGISTER_OBSERVATION(walking_gait_phase)
{
    walk_update(env);
    const float period = walk_ref.gait_period;
    float p = std::fmod(env->episode_length * env->step_dt, period) / period;
    if(walk_ref.mode != 0) p = walk_ref.phase;
    const bool still = walk_ref.still_steps > 0;
    const bool gate = walk_ref.still_steps >= 50 || !walk_ref.has_moved;
    if(still && gate && !walk_ref.stopping) return {0.0f, 0.0f};
    return
    {
        std::sin(2.0f * M_PI * p),
        std::cos(2.0f * M_PI * p)
    };
}
// keyboard velocity commands example
// change "velocity_commands" observation name in policy deploy.yaml to "keyboard_velocity_commands"
REGISTER_OBSERVATION(keyboard_velocity_commands)
{
    return current_command();
}

// Reference pose observation registration.
REGISTER_OBSERVATION(reference_pose)
{
    // Load animated walking.
    if(!env->cfg["episodic"].IsDefined())
    {
        walk_update(env);
        const auto & q = env->robot->data.joint_pos;
        std::vector<float> out(q.size());
        for(size_t j = 0; j < out.size(); ++j) out[j] = walk_ref.pose[j] - q[j];
        return out;
    }
    // Ensure data exist when being read.
    if(g_refclips.empty()
       || env->clip_index < 0
       || env->clip_index >= (int)g_refclips.size()
       || g_refclips[env->clip_index].empty())
    {
        return std::vector<float>(env->robot->data.joint_pos.size(), 0.0f);
    }

    // Clip duration selection.
    const auto episodic = env->cfg["episodic"];
    const float dur = episodic["clip_durations"][env->clip_index].as<float>();
    float end = dur;
    // Define ending time and ease-out time.
    if(env->cancel_time >= 0.0f) end = std::min(env->cancel_time, dur);
    const float ease_out_time = episodic["ease_out_time"].as<float>();
    const float ease_in_time = episodic["ease_in_time"]
    ? episodic["ease_in_time"].as<float>() : 1.0f;
    const float t = env->clip_time();
    // Collect the clip.
    const auto & clip = g_refclips[env->clip_index];
    const int last = (int)clip.size() - 1;
    const float pos = std::min(std::min(t, end) * g_reffps, (float)last);
    const int lo = (int)pos;
    const int hi = std::min(lo + 1, last);
    const float f = pos - lo;
    // Clamp ease-in and ease-out.
    const float ease_in  = std::clamp(t / ease_in_time, 0.0f, 1.0f);
    const float ease_out = std::clamp(1.0f - (t - end) / ease_out_time, 0.0f, 1.0f);

    const auto & q = env->robot->data.joint_pos;
    const auto & d = env->robot->data.default_joint_pos;
    std::vector<float> out(q.size());
    for(size_t j = 0; j < out.size(); ++j)
    {
        float ref = clip[lo][j] * (1.0f - f) + clip[hi][j] * f;
        ref = d[j] + ease_in * ease_out * (ref - d[j]);
        out[j] = ref - q[j];
    }
    return out;
}

}

State_RLBase::State_RLBase(int state_mode, std::string state_string)
: FSMState(state_mode, state_string) 
{
    auto cfg = param::config["FSM"][state_string];
    auto policy_dir = param::parser_policy_dir(cfg["policy_dir"].as<std::string>());

    YAML::Node deploy = YAML::LoadFile(policy_dir / "params" / "deploy.yaml");
    if(std::filesystem::exists(policy_dir / "params" / "walking_meta.csv"))
    {
        YAML::Node obs;
        for(auto it : deploy["observations"])
        {
            std::string k = it.first.as<std::string>();
            if(k == "velocity_commands")
            {
                k = "walking_velocity_commands";
            }
            if(k == "gait_phase")
            {
                k = "walking_gait_phase";
            }
            obs[k] = it.second;
        }
        deploy["observations"] = obs;
    }
    env = std::make_unique<isaaclab::ManagerBasedRLEnv>(
        deploy,
        std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(FSMState::lowstate)
    );
    env->alg = std::make_unique<isaaclab::OrtRunner>(policy_dir / "exported" / "policy.onnx");

    this->registered_checks.emplace_back(
        std::make_pair(
            [&]()->bool{ return isaaclab::mdp::bad_orientation(env.get(), 1.0); },
            FSMStringMap.right.at("Passive")
        )
    );
    const auto pdir = policy_dir / "params";
    if(std::filesystem::exists(pdir / "walking_meta.csv"))
    {
        auto & w = walk_ref;
        auto meta = isaaclab::load_csv((pdir / "walking_meta.csv").string());
        w.mode_clip.assign(meta[0].begin(), meta[0].end());
        w.durs = meta[1];
        w.speeds = meta[2];
        w.priority = meta[3];
        w.min_cmd = meta[4];
        w.stand_thr = meta[5][0];
        w.gait_period = env->cfg["observations"]["walking_gait_phase"]["params"]["period"].as<float>();
        auto csv = isaaclab::load_csv((pdir / "walking_clips.csv").string());
        w.clips.assign(w.durs.size(), {});
        for(auto & row : csv)
        {
            w.clips[(int)std::lround(row[0])].emplace_back(row.begin() + 1, row.end());
        }
        const auto & d0 = env->robot->data.default_joint_pos;
        const int legs[12] = {0, 1, 3, 4, 6, 7, 9, 10, 13, 14, 17, 18};
        w.stop_phases.clear();
        for(auto & c : w.clips)
        {
            int best = 0;
            float best_d = 1e9f;
            for(size_t t = 0; t < c.size(); t++)
            {
                float s = 0.0f;
                for(int j : legs)
                {
                    float e = c[t][j] - d0[j];
                    s += e * e;
                }
                if(s < best_d)
                {
                    best_d = s;
                    best = (int)t;
                }
            }
            w.stop_phases.push_back(best / (float)(c.size() - 1));
        }
        w.loaded = true;
    }
    is_episodic = env->cfg["episodic"].IsDefined();
    if(is_episodic)
    {
        const int n_clips = env->cfg["episodic"]["num_clips"].as<int>();
        auto csv = isaaclab::load_csv((policy_dir / "params" / "reference_clips.csv").string());
        g_refclips.assign(n_clips, {});
        for(auto & row:csv)
        {
            const int clip_i = (int)std::lround(row[0]);
            g_refclips[clip_i].emplace_back(row.begin() + 1, row.end());
        }
        for(int i = 0; i < n_clips; ++i)
        {
            if(g_refclips[i].empty())
            {
                spdlog::critical("There are no frames for this clip {}.", i);
                std::exit(-1);
            }
        }

        // Switch back to Velocity policy.
        this->registered_checks.emplace_back(
            std::make_pair(
                [this]()->bool{
                    if(!first_step_done)
                    {
                        return false;
                    }
                    const auto episodic = env->cfg["episodic"];
                    const float dur = episodic["clip_durations"][env->clip_index].as<float>();
                    float end = dur;
                    // Set end as cancellation time if it is defined and more than 0. 
                    if(env->cancel_time >= 0.0f)
                    {
                        end = std::min(env->cancel_time, dur);
                    }
                    const float tail = episodic["ease_out_time"].as<float>() + episodic["hold_time"].as<float>();
                    if(env->clip_time() < end + tail)
                    {
                        return false;
                    }
                    recenter_next = true;
                    return true;
                },
                FSMStringMap.right.at("Velocity")
            )
        );
        // Cancel button.
        if(cfg["cancel"])
        {
            unitree::common::dsl::Parser parser(cfg["cancel"].as<std::string>());
            auto ast = parser.Parse();
            // Define if button is pressed.
            auto cancel_pressed = unitree::common::dsl::Compile(*ast);
            this->registered_checks.emplace_back(
                std::make_pair(
                    // Check if clip is cancelled and set the cancellation time if the case.
                    [this, cancel_pressed]()->bool{
                        if(
                            first_step_done
                            && env->cancel_time < 0.0f
                            && cancel_pressed(FSMState::lowstate->joystick)
                        )
                        {
                            env->cancel_time = env->clip_time();
                        }
                        return false;
                    },
                    FSMStringMap.right.at("Velocity")
                )
            );
        }
    }
    // Animation trigger.
    else if(cfg["animation_triggers"])
    {
        // Set conditions per clip.
        const auto conditions = cfg["animation_triggers"].as<std::vector<std::string>>();
        for(
            int i = 0;
            i < static_cast<int>(conditions.size());
            ++i
        )
        {
            unitree::common::dsl::Parser parser(conditions[i]);
            auto ast = parser.Parse();
            auto pressed = unitree::common::dsl::Compile(*ast);
            this->registered_checks.emplace_back(
                std::make_pair(
                    [this, i, pressed]()->bool{
                        const auto now = std::chrono::steady_clock::now();
                        // Save command request.
                        if(pressed(FSMState::lowstate->joystick))
                        {
                            pending_clip = i;
                            pending_since = now;
                        }
                        // Return false if clip doesn't align to current i,
                        // or the delayed steps are not yet finished.
                        if(
                            pending_clip != i
                            || !first_step_done
                            || env->still_steps < STILL_STEPS
                        )
                        {
                            return false;
                        }
                        if(std::chrono::duration<double>(now - pending_since).count() > PENDING_TIMEOUT)
                        {
                            pending_clip = -1;
                            return false;
                        }
                        requested_clip = i;
                        pending_clip = -1;
                        return true;
                    },
                    FSMStringMap.right.at("Animation")
                )
            );
        }
    }
}

void State_RLBase::run()
{
    auto& cmd = lowcmd->msg_.motor_cmd();
    if(!first_step_done)
    {
        for(
            size_t i = 0;
            i < from_q.size();
            ++i
        ) {
            cmd[i].q() = from_q[i];
            cmd[i].kp() = from_kp[i];
            cmd[i].kd() = from_kd[i];
        }
        return;
    }

    if(!switch_started)
    {
        switch_start = std::chrono::steady_clock::now();
        switch_started = true;
    }

    const double elaps = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - switch_start
    ).count();
    const float blend = std::min(1.0, elaps/ SWITCH_TIME);

    for(
        size_t i = 0;
        i < from_kp.size();
        ++i
    ) {
        cmd[i].kp() = (1 - blend) * from_kp[i] + blend * env->robot->data.joint_stiffness[i];
        cmd[i].kd() = (1 - blend) * from_kd[i] + blend * env->robot->data.joint_damping[i];
    }
    auto action = env->action_manager->processed_actions();
    for(
        int i = 0;
        i < env->robot->data.joint_ids_map.size();
        i++
    ) {
        int m = env->robot->data.joint_ids_map[i];
        cmd[m].q() = (1 - blend) * from_q[m] + blend * action[i];
    }
    // auto action = env->action_manager->processed_actions();
    // for(int i(0); i < env->robot->data.joint_ids_map.size(); i++) {
    //     lowcmd->msg_.motor_cmd()[env->robot->data.joint_ids_map[i]].q() = action[i];
    // }
}
