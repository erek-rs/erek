//! Declarative ArkTS UI tree node representation (`UiNode`) with explicit
//! iterative `Clone`, `PartialEq`, `Eq`, `Debug`, and `Drop` implementations
//! (`0` recursion).

/// Non-recursive clause descriptor for [`UiNode::Repeat`].
///
/// Child [`UiNode`] lists for `.each(...)` and `.template(...)` clauses are
/// stored in the owning [`UiNode::Repeat::bodies`] table and referenced by
/// `body_idx` so [`RepeatClauseKind`] itself is completely non-recursive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RepeatClauseKind {
    /// `.each((param) => { bodies[body_idx] })`
    Each { param: String, body_idx: usize },
    /// `.template(type_arg, (param) => { bodies[body_idx] }[, opts])`
    Template {
        type_arg: String,
        param: String,
        body_idx: usize,
        opts: Option<String>,
    },
    /// `.key(args)`, `.templateId(args)`, `.virtualScroll(args)`, `.totalCount(args)`, `.onMove(args)`
    Modifier { name: String, args: String },
}

/// Reconstructed declarative UI node inside `build()` or `@Builder`.
pub(crate) enum UiNode {
    Component {
        name: String,
        args: String,
        attrs: Vec<(String, String)>,
        children: Vec<UiNode>,
    },
    CustomChild {
        name: String,
        props: Option<String>,
    },
    If {
        cond: String,
        then_body: Vec<UiNode>,
        else_body: Vec<UiNode>,
    },
    ForEach {
        is_lazy: bool,
        arr: String,
        item_param: String,
        idx_param: Option<String>,
        body: Vec<UiNode>,
        key_gen: Option<String>,
    },
    Repeat {
        arr: String,
        clauses: Vec<RepeatClauseKind>,
        bodies: Vec<Vec<UiNode>>,
    },
    RawStmt(String),
}

impl Clone for UiNode {
    fn clone(&self) -> Self {
        enum Step<'a> {
            Eval(&'a UiNode),
            FinishComp {
                name: String,
                args: String,
                attrs: Vec<(String, String)>,
                len: usize,
            },
            FinishIf {
                cond: String,
                then_len: usize,
                else_len: usize,
            },
            FinishForEach {
                is_lazy: bool,
                arr: String,
                item_param: String,
                idx_param: Option<String>,
                key_gen: Option<String>,
                len: usize,
            },
            FinishRepeat {
                arr: String,
                clauses: Vec<RepeatClauseKind>,
                body_lens: Vec<usize>,
            },
        }
        match self {
            UiNode::CustomChild { name, props } => {
                return UiNode::CustomChild {
                    name: name.clone(),
                    props: props.clone(),
                };
            }
            UiNode::RawStmt(s) => return UiNode::RawStmt(s.clone()),
            _ => {}
        }
        let mut steps = vec![Step::Eval(self)];
        let mut vals: Vec<UiNode> = Vec::new();
        while let Some(step) = steps.pop() {
            match step {
                Step::Eval(node) => match node {
                    UiNode::CustomChild { name, props } => vals.push(UiNode::CustomChild {
                        name: name.clone(),
                        props: props.clone(),
                    }),
                    UiNode::RawStmt(s) => vals.push(UiNode::RawStmt(s.clone())),
                    UiNode::Component {
                        name,
                        args,
                        attrs,
                        children,
                    } => {
                        steps.push(Step::FinishComp {
                            name: name.clone(),
                            args: args.clone(),
                            attrs: attrs.clone(),
                            len: children.len(),
                        });
                        for c in children.iter().rev() {
                            steps.push(Step::Eval(c));
                        }
                    }
                    UiNode::If {
                        cond,
                        then_body,
                        else_body,
                    } => {
                        steps.push(Step::FinishIf {
                            cond: cond.clone(),
                            then_len: then_body.len(),
                            else_len: else_body.len(),
                        });
                        for c in else_body.iter().rev() {
                            steps.push(Step::Eval(c));
                        }
                        for c in then_body.iter().rev() {
                            steps.push(Step::Eval(c));
                        }
                    }
                    UiNode::ForEach {
                        is_lazy,
                        arr,
                        item_param,
                        idx_param,
                        body,
                        key_gen,
                    } => {
                        steps.push(Step::FinishForEach {
                            is_lazy: *is_lazy,
                            arr: arr.clone(),
                            item_param: item_param.clone(),
                            idx_param: idx_param.clone(),
                            key_gen: key_gen.clone(),
                            len: body.len(),
                        });
                        for c in body.iter().rev() {
                            steps.push(Step::Eval(c));
                        }
                    }
                    UiNode::Repeat {
                        arr,
                        clauses,
                        bodies,
                    } => {
                        let body_lens = bodies.iter().map(Vec::len).collect();
                        steps.push(Step::FinishRepeat {
                            arr: arr.clone(),
                            clauses: clauses.clone(),
                            body_lens,
                        });
                        for b in bodies.iter().rev() {
                            for c in b.iter().rev() {
                                steps.push(Step::Eval(c));
                            }
                        }
                    }
                },
                Step::FinishComp {
                    name,
                    args,
                    attrs,
                    len,
                } => {
                    let children = vals.split_off(vals.len() - len);
                    vals.push(UiNode::Component {
                        name,
                        args,
                        attrs,
                        children,
                    });
                }
                Step::FinishIf {
                    cond,
                    then_len,
                    else_len,
                } => {
                    let else_body = vals.split_off(vals.len() - else_len);
                    let then_body = vals.split_off(vals.len() - then_len);
                    vals.push(UiNode::If {
                        cond,
                        then_body,
                        else_body,
                    });
                }
                Step::FinishForEach {
                    is_lazy,
                    arr,
                    item_param,
                    idx_param,
                    key_gen,
                    len,
                } => {
                    let body = vals.split_off(vals.len() - len);
                    vals.push(UiNode::ForEach {
                        is_lazy,
                        arr,
                        item_param,
                        idx_param,
                        body,
                        key_gen,
                    });
                }
                Step::FinishRepeat {
                    arr,
                    clauses,
                    body_lens,
                } => {
                    let mut bodies = Vec::with_capacity(body_lens.len());
                    for blen in body_lens.into_iter().rev() {
                        bodies.push(vals.split_off(vals.len() - blen));
                    }
                    bodies.reverse();
                    vals.push(UiNode::Repeat {
                        arr,
                        clauses,
                        bodies,
                    });
                }
            }
        }
        vals.pop().unwrap_or_else(|| UiNode::RawStmt(String::new()))
    }
}

impl PartialEq for UiNode {
    fn eq(&self, other: &Self) -> bool {
        let mut stack = vec![(self, other)];
        while let Some((a, b)) = stack.pop() {
            match (a, b) {
                (
                    UiNode::Component {
                        name: n1,
                        args: a1,
                        attrs: at1,
                        children: c1,
                    },
                    UiNode::Component {
                        name: n2,
                        args: a2,
                        attrs: at2,
                        children: c2,
                    },
                ) => {
                    if n1 != n2 || a1 != a2 || at1 != at2 || c1.len() != c2.len() {
                        return false;
                    }
                    stack.extend(c1.iter().zip(c2.iter()));
                }
                (
                    UiNode::CustomChild {
                        name: n1,
                        props: p1,
                    },
                    UiNode::CustomChild {
                        name: n2,
                        props: p2,
                    },
                ) => {
                    if n1 != n2 || p1 != p2 {
                        return false;
                    }
                }
                (
                    UiNode::If {
                        cond: c1,
                        then_body: t1,
                        else_body: e1,
                    },
                    UiNode::If {
                        cond: c2,
                        then_body: t2,
                        else_body: e2,
                    },
                ) => {
                    if c1 != c2 || t1.len() != t2.len() || e1.len() != e2.len() {
                        return false;
                    }
                    stack.extend(e1.iter().zip(e2.iter()));
                    stack.extend(t1.iter().zip(t2.iter()));
                }
                (
                    UiNode::ForEach {
                        is_lazy: l1,
                        arr: ar1,
                        item_param: ip1,
                        idx_param: ix1,
                        body: b1,
                        key_gen: k1,
                    },
                    UiNode::ForEach {
                        is_lazy: l2,
                        arr: ar2,
                        item_param: ip2,
                        idx_param: ix2,
                        body: b2,
                        key_gen: k2,
                    },
                ) => {
                    if l1 != l2
                        || ar1 != ar2
                        || ip1 != ip2
                        || ix1 != ix2
                        || k1 != k2
                        || b1.len() != b2.len()
                    {
                        return false;
                    }
                    stack.extend(b1.iter().zip(b2.iter()));
                }
                (
                    UiNode::Repeat {
                        arr: a1,
                        clauses: cl1,
                        bodies: b1,
                    },
                    UiNode::Repeat {
                        arr: a2,
                        clauses: cl2,
                        bodies: b2,
                    },
                ) => {
                    if a1 != a2 || cl1 != cl2 || b1.len() != b2.len() {
                        return false;
                    }
                    for (s1, s2) in b1.iter().zip(b2.iter()) {
                        if s1.len() != s2.len() {
                            return false;
                        }
                        stack.extend(s1.iter().zip(s2.iter()));
                    }
                }
                (UiNode::RawStmt(s1), UiNode::RawStmt(s2)) => {
                    if s1 != s2 {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        true
    }
}

impl Eq for UiNode {}

impl std::fmt::Debug for UiNode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        enum Task<'a> {
            Node(&'a UiNode),
            Nodes(&'a [UiNode]),
            BodyLists(&'a [Vec<UiNode>]),
            Raw(&'static str),
            Owned(String),
        }
        fn push_list<'a>(tasks: &mut Vec<Task<'a>>, slice: &'a [UiNode]) {
            tasks.push(Task::Raw("]"));
            if !slice.is_empty() {
                tasks.push(Task::Nodes(slice));
            }
            tasks.push(Task::Raw("["));
        }
        let mut tasks = vec![Task::Node(self)];
        while let Some(task) = tasks.pop() {
            match task {
                Task::Raw(s) => f.write_str(s)?,
                Task::Owned(s) => f.write_str(&s)?,
                Task::Nodes(slice) => {
                    if let Some((first, rest)) = slice.split_first() {
                        if !rest.is_empty() {
                            tasks.push(Task::Nodes(rest));
                            tasks.push(Task::Raw(", "));
                        }
                        tasks.push(Task::Node(first));
                    }
                }
                Task::BodyLists(lists) => {
                    if let Some((first, rest)) = lists.split_first() {
                        if !rest.is_empty() {
                            tasks.push(Task::BodyLists(rest));
                            tasks.push(Task::Raw(", "));
                        }
                        push_list(&mut tasks, first);
                    }
                }
                Task::Node(node) => match node {
                    UiNode::CustomChild { name, props } => {
                        write!(f, "CustomChild {{ name: {name:?}, props: {props:?} }}")?;
                    }
                    UiNode::RawStmt(s) => write!(f, "RawStmt({s:?})")?,
                    UiNode::Component {
                        name,
                        args,
                        attrs,
                        children,
                    } => {
                        write!(
                            f,
                            "Component {{ name: {name:?}, args: {args:?}, attrs: {attrs:?}, children: "
                        )?;
                        tasks.push(Task::Raw(" }"));
                        push_list(&mut tasks, children);
                    }
                    UiNode::If {
                        cond,
                        then_body,
                        else_body,
                    } => {
                        write!(f, "If {{ cond: {cond:?}, then_body: ")?;
                        tasks.push(Task::Raw(" }"));
                        push_list(&mut tasks, else_body);
                        tasks.push(Task::Raw(", else_body: "));
                        push_list(&mut tasks, then_body);
                    }
                    UiNode::ForEach {
                        is_lazy,
                        arr,
                        item_param,
                        idx_param,
                        body,
                        key_gen,
                    } => {
                        write!(
                            f,
                            "ForEach {{ is_lazy: {is_lazy:?}, arr: {arr:?}, item_param: {item_param:?}, idx_param: {idx_param:?}, body: "
                        )?;
                        tasks.push(Task::Owned(format!(", key_gen: {key_gen:?} }}")));
                        push_list(&mut tasks, body);
                    }
                    UiNode::Repeat {
                        arr,
                        clauses,
                        bodies,
                    } => {
                        write!(f, "Repeat {{ arr: {arr:?}, clauses: {clauses:?}, bodies: [")?;
                        tasks.push(Task::Raw("] }"));
                        if !bodies.is_empty() {
                            tasks.push(Task::BodyLists(bodies));
                        }
                    }
                },
            }
        }
        Ok(())
    }
}

impl Drop for UiNode {
    fn drop(&mut self) {
        let mut stack: Vec<UiNode> = Vec::new();
        match self {
            UiNode::Component { children, .. } => stack.extend(std::mem::take(children)),
            UiNode::If {
                then_body,
                else_body,
                ..
            } => {
                stack.extend(std::mem::take(then_body));
                stack.extend(std::mem::take(else_body));
            }
            UiNode::ForEach { body, .. } => stack.extend(std::mem::take(body)),
            UiNode::Repeat { bodies, .. } => {
                for mut b in std::mem::take(bodies) {
                    stack.extend(std::mem::take(&mut b));
                }
            }
            UiNode::CustomChild { .. } | UiNode::RawStmt(_) => return,
        }
        while let Some(mut cur) = stack.pop() {
            match &mut cur {
                UiNode::Component { children, .. } => stack.extend(std::mem::take(children)),
                UiNode::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    stack.extend(std::mem::take(then_body));
                    stack.extend(std::mem::take(else_body));
                }
                UiNode::ForEach { body, .. } => stack.extend(std::mem::take(body)),
                UiNode::Repeat { bodies, .. } => {
                    for mut b in std::mem::take(bodies) {
                        stack.extend(std::mem::take(&mut b));
                    }
                }
                UiNode::CustomChild { .. } | UiNode::RawStmt(_) => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::ui_emit::render_ui_nodes;
    use super::*;

    #[test]
    fn deep_ui_node_traits_and_render_survive_256k_stack() {
        let handle = std::thread::Builder::new()
            .name("arkui-uinode-256k".to_string())
            .stack_size(256 * 1024)
            .spawn(|| {
                let mut cur = UiNode::Component {
                    name: "Text".to_string(),
                    args: "\"leaf\"".to_string(),
                    attrs: vec![("fontSize".to_string(), "14".to_string())],
                    children: Vec::new(),
                };
                for depth in 0..640usize {
                    cur = match depth % 4 {
                        1 => UiNode::Repeat {
                            arr: "this.items".to_string(),
                            clauses: vec![
                                RepeatClauseKind::Each {
                                    param: "ri".to_string(),
                                    body_idx: 0,
                                },
                                RepeatClauseKind::Modifier {
                                    name: "virtualScroll".to_string(),
                                    args: String::new(),
                                },
                            ],
                            bodies: vec![vec![cur]],
                        },
                        2 => UiNode::If {
                            cond: "this.flag".to_string(),
                            then_body: vec![cur],
                            else_body: vec![UiNode::CustomChild {
                                name: "Badge".to_string(),
                                props: None,
                            }],
                        },
                        3 => UiNode::ForEach {
                            is_lazy: false,
                            arr: "this.rows".to_string(),
                            item_param: "row".to_string(),
                            idx_param: None,
                            body: vec![cur],
                            key_gen: None,
                        },
                        _ => UiNode::Component {
                            name: "Column".to_string(),
                            args: String::new(),
                            attrs: vec![("width".to_string(), "\"100%\"".to_string())],
                            children: vec![cur],
                        },
                    };
                }

                let cloned = cur.clone();
                assert_eq!(cur, cloned);
                let dbg = format!("{cloned:?}");
                assert!(dbg.contains("Repeat") && dbg.contains("leaf"));
                let mut emitted = String::new();
                render_ui_nodes(std::slice::from_ref(&cloned), 1, &mut emitted);
                assert!(emitted.contains("Repeat(this.items)"));
                assert!(emitted.contains("Text(\"leaf\")"));
                drop(cloned);
                drop(cur);
            })
            .expect("spawn 256 KiB thread");
        handle.join().expect("256 KiB UiNode test panicked");
    }
}
